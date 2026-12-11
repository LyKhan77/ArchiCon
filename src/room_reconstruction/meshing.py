"""CPU TSDF surface integration in relative scene units; no metric conversion."""
import numpy as np
from .camera_geometry import validate_pose


def integration_arrays(frame, mask, depth_trunc):
    depth=np.asarray(frame['depth']);rgb=np.asarray(frame['processed_rgb'])
    K=np.asarray(frame['K'],float);E=np.asarray(frame['w2c'],float);mask=np.asarray(mask,bool)
    if E.shape==(3,4):E=np.vstack([E,[0,0,0,1]])
    validate_pose(E)
    if (depth.ndim!=2 or mask.shape!=depth.shape or rgb.shape!=(*depth.shape,3) or rgb.dtype!=np.uint8
            or K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0
            or not np.allclose(K[2],[0,0,1]) or not np.isfinite(depth_trunc) or depth_trunc<=0):
        raise ValueError('Invalid RGB/depth/mask/camera integration contract')
    valid=mask & np.isfinite(depth) & (depth>0) & (depth<depth_trunc)
    return np.ascontiguousarray(np.where(valid,depth,0),dtype=np.float32),np.ascontiguousarray(rgb),K,E


def integrate_mesh(frames, voxel_length, sdf_trunc, depth_trunc):
    if not np.isfinite([voxel_length,sdf_trunc]).all() or voxel_length<=0 or sdf_trunc<=voxel_length:
        raise ValueError('TSDF truncation must exceed positive voxel length')
    import open3d as o
    volume=o.pipelines.integration.ScalableTSDFVolume(voxel_length=voxel_length,sdf_trunc=sdf_trunc,
        color_type=o.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=2)
    for frame,mask in frames:
        depth,rgb,K,E=integration_arrays(frame,mask,depth_trunc)
        h,w=depth.shape
        rgbd=o.geometry.RGBDImage.create_from_color_and_depth(o.geometry.Image(rgb),o.geometry.Image(depth),
            depth_scale=1.,depth_trunc=depth_trunc,convert_rgb_to_intensity=False)
        intrinsic=o.camera.PinholeCameraIntrinsic(w,h,K[0,0],K[1,1],K[0,2],K[1,2])
        volume.integrate(rgbd,intrinsic,E)
    mesh=volume.extract_triangle_mesh()
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def unit_colors(colors):
    """Open3D extraction already returns 0..1 for float colour input; clip per value, never rescale the mesh."""
    return np.clip(np.asarray(colors,float),0.0,1.0)


# Open3D 0.19 extracts a mesh from at most 2^18 TSDF blocks; above that it reads out of bounds and kills the process
# (measured on the RTX 5080, 2026-12-10: 261,160 blocks work, 263,311 do not).
MAX_BLOCKS=2**18


class TSDFTooLarge(RuntimeError):
    """The scene needs more TSDF blocks at this voxel length than Open3D can extract."""


def fitted_voxel_mesh(integrate, voxel_length):
    """(mesh, voxel length used): `integrate(voxel_length)`, with voxels a quarter larger until the mesh fits."""
    while True:
        try:return integrate(voxel_length),voxel_length
        except TSDFTooLarge:voxel_length*=1.25


def integrate_mesh_gpu(frames, voxel_length, sdf_trunc, depth_trunc, device='CUDA:0', block_resolution=8, block_count=None,
                       max_blocks=MAX_BLOCKS):
    """Same masked RGB-D TSDF as integrate_mesh on an Open3D VoxelBlockGrid (GPU). Raises TSDFTooLarge above `max_blocks`.

    The GPU grid is allocated at its full size (3.4 GiB): growing it holds the old grid, the new one and a copy of the
    blocks at once, which ran a mesh that needs 6 GiB out of memory on a 16 GiB GPU.

    weight_threshold=1 keeps every observed voxel, matching the CPU ScalableTSDFVolume extraction.
    """
    if not np.isfinite([voxel_length,sdf_trunc]).all() or voxel_length<=0 or sdf_trunc<=voxel_length:
        raise ValueError('TSDF truncation must exceed positive voxel length')
    import open3d as o
    dev=o.core.Device(device);gpu=device.startswith('CUDA')
    if gpu:o.core.cuda.release_cache()
    if block_count is None:block_count=MAX_BLOCKS*5//4 if gpu else 40000
    grid=o.t.geometry.VoxelBlockGrid(attr_names=('tsdf','weight','color'),attr_dtypes=(o.core.float32,)*3,
        attr_channels=((1),(1),(3)),voxel_size=voxel_length,block_resolution=block_resolution,block_count=block_count,device=dev)
    multiplier=float(sdf_trunc/voxel_length)
    for frame,mask in frames:
        depth,rgb,K,E=integration_arrays(frame,mask,depth_trunc)
        depth_image=o.t.geometry.Image(o.core.Tensor(depth)).to(dev)
        # Float depth requires float colour (Open3D accepts float/float or uint16/uint8).
        color_image=o.t.geometry.Image(o.core.Tensor(np.ascontiguousarray(rgb,np.float32)/255.0)).to(dev)
        intrinsic=o.core.Tensor(K,o.core.float64);extrinsic=o.core.Tensor(E,o.core.float64)
        try:blocks=grid.compute_unique_block_coordinates(depth_image,intrinsic,extrinsic,1.0,float(depth_trunc),multiplier)
        except RuntimeError as exc:
            # A frame masked out completely (other frames own all it saw) adds nothing, as on the CPU path; Open3D raises.
            if 'No block is touched' not in str(exc):raise
            continue
        grid.integrate(blocks,depth_image,color_image,intrinsic,intrinsic,extrinsic,1.0,float(depth_trunc),multiplier)
        if grid.hashmap().size()>max_blocks:raise TSDFTooLarge(f'More than {max_blocks} TSDF blocks at voxel length {voxel_length:.4g}')
    mesh=grid.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
    mesh.vertex_colors=o.utility.Vector3dVector(unit_colors(np.asarray(mesh.vertex_colors)))
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def mesh_topology(vertices, triangles):
    """Component and edge statistics with NumPy/SciPy, lean enough for multi-million-triangle meshes.

    Components join triangles that share an edge (as Open3D cluster_connected_triangles). Edge counts follow
    get_non_manifold_edges: non-manifold = more than two triangles; boundary-or-non-manifold = not exactly two.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    t=np.asarray(triangles);v=np.asarray(vertices,float);count=len(t)
    # One integer per triangle side (smaller vertex, larger vertex); sides of the same edge end up next to each other.
    edge=np.concatenate([np.minimum(t[:,a],t[:,b]).astype(np.int64)*len(v)+np.maximum(t[:,a],t[:,b]) for a,b in ((0,1),(1,2),(2,0))])
    order=np.argsort(edge);edge=edge[order]
    owner=(order%count).astype(np.int32);del order
    same=edge[1:]==edge[:-1];del edge
    uses=np.diff(np.flatnonzero(np.r_[True,~same,True]))
    graph=coo_matrix((np.ones(int(same.sum()),np.int8),(owner[:-1][same],owner[1:][same])),shape=(count,count));del owner,same
    _,labels=connected_components(graph,directed=False);del graph
    sizes=np.bincount(labels);areas=np.empty(count)
    for k in range(0,count,1<<16):
        a,b,c=(v[t[k:k+(1<<16),j]] for j in range(3))
        areas[k:k+(1<<16)]=.5*np.linalg.norm(np.cross(b-a,c-a),axis=1)
    return dict(component_count=len(sizes),largest_component_triangle_counts=sorted(map(int,sizes),reverse=True)[:20],
        component_surface_area_sum=float(np.bincount(labels,weights=areas).sum()),
        nonmanifold_edge_count=int((uses>2).sum()),boundary_or_nonmanifold_edge_count=int((uses!=2).sum()))
