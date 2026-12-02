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


def register_segments(source, target, max_distance, device):
    """Point-to-plane ICP (two scales); `transform` maps source points onto the target."""
    import open3d as o3d
    reg = o3d.t.pipelines.registration
    dev = o3d.core.Device(device)
    result = reg.multi_scale_icp(
        source.to(dev), target.to(dev),
        o3d.utility.DoubleVector([max_distance / 2, max_distance / 4]),
        [reg.ICPConvergenceCriteria(relative_fitness=1e-6, relative_rmse=1e-6, max_iteration=50)] * 2,
        o3d.utility.DoubleVector([max_distance, max_distance / 2]),
        o3d.core.Tensor(np.eye(4), o3d.core.float64), reg.TransformationEstimationPointToPlane())
    transform = result.transformation.cpu().numpy()
    information = reg.get_information_matrix(source.to(dev), target.to(dev), max_distance / 2,
                                             o3d.core.Tensor(transform, o3d.core.float64)).cpu().numpy()
    return dict(transform=transform, fitness=float(result.fitness), inlier_rmse=float(result.inlier_rmse),
                information=information)


def identity_edge(source, target, max_distance, device):
    """Edge that keeps the existing relative pose (consistent COLMAP neighbours); fitness, RMSE and information at it."""
    import open3d as o3d
    reg = o3d.t.pipelines.registration
    dev = o3d.core.Device(device); identity = o3d.core.Tensor(np.eye(4), o3d.core.float64)
    result = reg.evaluate_registration(source.to(dev), target.to(dev), max_distance / 2, identity)
    information = reg.get_information_matrix(source.to(dev), target.to(dev), max_distance / 2, identity).cpu().numpy()
    return dict(transform=np.eye(4), fitness=float(result.fitness), inlier_rmse=float(result.inlier_rmse),
                information=information)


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
    Only segments connected to segment 0 are optimised; the others keep the identity (their placement).
    """
    import open3d as o3d
    reg = o3d.pipelines.registration
    reached, grew = {0}, True
    while grew:
        grew = False
        for edge in edges:
            ends = {int(edge['source']), int(edge['target'])}
            if ends & reached and not ends <= reached:
                reached |= ends; grew = True
    order = sorted(reached); node = {k: i for i, k in enumerate(order)}
    graph = reg.PoseGraph()
    for _ in order:
        graph.nodes.append(reg.PoseGraphNode(np.eye(4)))
    for edge in edges:
        if int(edge['source']) in node:
            graph.edges.append(reg.PoseGraphEdge(node[int(edge['source'])], node[int(edge['target'])],
                                                 np.asarray(edge['transform'], float),
                                                 np.asarray(edge['information'], float), uncertain=bool(edge['loop'])))
    reg.global_optimization(graph, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
                            reg.GlobalOptimizationOption(max_correspondence_distance=max_distance,
                                                         edge_prune_threshold=.25, reference_node=0))
    poses = [np.asarray(item.pose, float) for item in graph.nodes]
    base = np.linalg.inv(poses[0])  # keep segment 0 exactly fixed
    return [base @ poses[node[k]] if k in node else np.eye(4) for k in range(n)]
