"""Dense multi-frame refinement between visit segments (Open3D; GPU when available).

Each visit segment becomes one world-space point cloud from many frames. Successive segments of one component keep
their COLMAP relative pose (identity edges, measured at identity). Junctions between components and revisit loops are
registered with point-to-plane ICP and kept only when they overlap as well as the job's own odometry. A pose graph
turns the edges into one rigid correction per segment, with segment 0 fixed.
"""
import numpy as np

FITNESS_FRACTION = .5   # a kept loop reaches at least half the median odometry fitness
RMSE_FACTOR = 2         # and at most twice the median odometry inlier RMSE


def frames_cloud(depth, K, w2c, voxel, device, stride=4):
    """World-space points from every `stride`-th pixel of valid depth, voxel-downsampled, with normals."""
    import open3d as o3d
    chunks = []
    for d, k, e in zip(depth, K, w2c):
        d = np.asarray(d, float)
        v, u = np.mgrid[:d.shape[0]:stride, :d.shape[1]:stride]
        z = d[v, u]; ok = np.isfinite(z) & (z > 0)
        camera = np.linalg.inv(np.asarray(k, float)) @ np.stack([u[ok], v[ok], np.ones(ok.sum())]) * z[ok]
        E = np.eye(4); E[:np.asarray(e).shape[0]] = np.asarray(e, float)
        c2w = np.linalg.inv(E)
        chunks.append((c2w[:3, :3] @ camera + c2w[:3, 3:4]).T)
    dev = o3d.core.Device(device)
    cloud = o3d.t.geometry.PointCloud(dev)
    cloud.point.positions = o3d.core.Tensor(np.concatenate(chunks).astype(np.float32), device=dev)
    cloud = cloud.voxel_down_sample(voxel)
    cloud.estimate_normals(max_nn=30, radius=3 * voxel)
    return cloud


def register_segments(source, target, max_distance, device, score_distance=None, init=None):
    """Point-to-plane ICP (two scales); `transform` maps source points onto the target.

    Fitness, RMSE and information are scored at `score_distance / 2` (default: `max_distance`), so edges searched
    with different reaches are compared like for like.
    """
    import open3d as o3d
    reg = o3d.t.pipelines.registration
    dev = o3d.core.Device(device)
    start = np.eye(4) if init is None else np.asarray(init, float)
    try:
        result = reg.multi_scale_icp(
            source.to(dev), target.to(dev),
            o3d.utility.DoubleVector([max_distance / 2, max_distance / 4]),
            [reg.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=50)] * 2,
            o3d.utility.DoubleVector([max_distance, max_distance / 2]),
            o3d.core.Tensor(start, o3d.core.float64),
            reg.TransformationEstimationPointToPlane())
    except RuntimeError as exc:
        # Overlap that does not constrain all six degrees of freedom (e.g. one flat patch): no edge, not a crash.
        if 'Singular 6x6' not in str(exc):
            raise
        return dict(fitness=0.0, inlier_rmse=0.0, information=np.zeros((6, 6)), transform=start)
    transform = result.transformation.cpu().numpy()
    scored = _score(source.to(dev), target.to(dev), (score_distance or max_distance) / 2, transform)
    return dict(scored, transform=transform)


def _score(source, target, distance, transform):
    import open3d as o3d
    reg = o3d.t.pipelines.registration
    T = o3d.core.Tensor(np.asarray(transform, float), o3d.core.float64)
    result = reg.evaluate_registration(source, target, distance, T)
    if float(result.fitness) == 0:  # Open3D raises on an information matrix without correspondences
        return dict(fitness=0.0, inlier_rmse=0.0, information=np.zeros((6, 6)))
    return dict(fitness=float(result.fitness), inlier_rmse=float(result.inlier_rmse),
                information=reg.get_information_matrix(source, target, distance, T).cpu().numpy())


def global_register(source, target, voxel, max_distance, device):
    """Placement without a good initial guess: FPFH features + RANSAC (rigid), then the point-to-plane ICP of
    register_segments from that start. `transform` maps source points onto the target."""
    import open3d as o3d
    reg = o3d.pipelines.registration
    def prepared(cloud):
        legacy = cloud.to_legacy().voxel_down_sample(voxel)
        legacy.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
        return legacy, reg.compute_fpfh_feature(legacy, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))
    (s, fs), (t, ft) = prepared(source), prepared(target)
    o3d.utility.random.seed(0)
    coarse = reg.registration_ransac_based_on_feature_matching(
        s, t, fs, ft, True, 1.5 * voxel, reg.TransformationEstimationPointToPoint(False), 3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(.9), reg.CorrespondenceCheckerBasedOnDistance(1.5 * voxel)],
        reg.RANSACConvergenceCriteria(100000, .999))
    fine = register_segments(source, target, max_distance, device, init=coarse.transformation)
    return dict(fine, coarse_fitness=float(coarse.fitness))


def identity_edge(source, target, max_distance, device):
    """Edge that keeps the existing relative pose (consistent COLMAP neighbours); fitness, RMSE and information at it."""
    import open3d as o3d
    dev = o3d.core.Device(device)
    return dict(_score(source.to(dev), target.to(dev), max_distance / 2, np.eye(4)), transform=np.eye(4))


def select_loop_edges(loop_results, odometry_results):
    """Keep loops at least as trustworthy as the job's own consecutive-segment registrations."""
    if not odometry_results:
        return []
    fitness = float(np.median([r['fitness'] for r in odometry_results]))
    rmse = float(np.median([r['inlier_rmse'] for r in odometry_results]))
    return [r for r in loop_results
            if r['fitness'] >= FITNESS_FRACTION * fitness and r['inlier_rmse'] <= RMSE_FACTOR * rmse]


def optimise_segments(n, edges, max_distance):
    """Pose graph over segments; returns corrections C_k (world point p of segment k becomes C_k p), C_0 = I.

    Edge (source, target, transform) means transform maps source points onto target: inv(C_t) C_s ~ transform.
    Each connected group of segments is optimised on its own with its lowest node fixed (node 0 for the root's
    group), so a group without a link to the root still aligns internally and keeps its placement.
    """
    import open3d as o3d
    reg = o3d.pipelines.registration
    group = list(range(n))
    def find(k):
        while group[k] != k:
            k = group[k]
        return k
    for edge in edges:
        a, b = sorted((find(int(edge['source'])), find(int(edge['target']))))
        group[b] = a
    corrections = [np.eye(4) for _ in range(n)]
    for anchor in sorted({find(k) for k in range(n)}):
        members = [k for k in range(n) if find(k) == anchor]
        inside = [e for e in edges if find(int(e['source'])) == anchor]
        if not inside:
            continue
        node = {k: i for i, k in enumerate(members)}
        graph = reg.PoseGraph()
        for _ in members:
            graph.nodes.append(reg.PoseGraphNode(np.eye(4)))
        for edge in inside:
            graph.edges.append(reg.PoseGraphEdge(node[int(edge['source'])], node[int(edge['target'])],
                                                 np.asarray(edge['transform'], float),
                                                 np.asarray(edge['information'], float), uncertain=bool(edge['loop'])))
        reg.global_optimization(graph, reg.GlobalOptimizationLevenbergMarquardt(),
                                reg.GlobalOptimizationConvergenceCriteria(),
                                reg.GlobalOptimizationOption(max_correspondence_distance=max_distance,
                                                             edge_prune_threshold=.25, reference_node=0))
        poses = [np.asarray(item.pose, float) for item in graph.nodes]
        base = np.linalg.inv(poses[0])  # keep the anchor exactly fixed
        for k in members:
            corrections[k] = base @ poses[node[k]]
    return corrections
