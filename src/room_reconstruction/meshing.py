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


def integrate_mesh_gpu(frames, voxel_length, sdf_trunc, depth_trunc, device='CUDA:0', block_resolution=8, block_count=40000):
    """Same masked RGB-D TSDF as integrate_mesh on an Open3D VoxelBlockGrid (GPU); the hash map grows as needed.

    weight_threshold=1 keeps every observed voxel, matching the CPU ScalableTSDFVolume extraction.
    """
    if not np.isfinite([voxel_length,sdf_trunc]).all() or voxel_length<=0 or sdf_trunc<=voxel_length:
        raise ValueError('TSDF truncation must exceed positive voxel length')
    import open3d as o
    dev=o.core.Device(device)
    grid=o.t.geometry.VoxelBlockGrid(attr_names=('tsdf','weight','color'),attr_dtypes=(o.core.float32,)*3,
        attr_channels=((1),(1),(3)),voxel_size=voxel_length,block_resolution=block_resolution,block_count=block_count,device=dev)
    multiplier=float(sdf_trunc/voxel_length)
    for frame,mask in frames:
        depth,rgb,K,E=integration_arrays(frame,mask,depth_trunc)
        depth_image=o.t.geometry.Image(o.core.Tensor(depth)).to(dev)
        # Float depth requires float colour (Open3D accepts float/float or uint16/uint8).
        color_image=o.t.geometry.Image(o.core.Tensor(np.ascontiguousarray(rgb,np.float32)/255.0)).to(dev)
        intrinsic=o.core.Tensor(K,o.core.float64);extrinsic=o.core.Tensor(E,o.core.float64)
        blocks=grid.compute_unique_block_coordinates(depth_image,intrinsic,extrinsic,1.0,float(depth_trunc),multiplier)
        grid.integrate(blocks,depth_image,color_image,intrinsic,intrinsic,extrinsic,1.0,float(depth_trunc),multiplier)
    mesh=grid.extract_triangle_mesh(weight_threshold=1.0).to_legacy()
    colors=np.asarray(mesh.vertex_colors)
    if len(colors) and colors.max()>1.0:
        mesh.vertex_colors=o.utility.Vector3dVector(colors/255.0)
    mesh.remove_degenerate_triangles();mesh.remove_duplicated_triangles();mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh
