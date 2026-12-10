import importlib.util
import unittest

import numpy as np

from room_reconstruction.meshing import TSDFTooLarge, fitted_voxel_mesh, integrate_mesh, integrate_mesh_gpu

HAS_OPEN3D = importlib.util.find_spec('open3d') is not None


def plane_frames(count=6):
    K = np.array([[60., 0, 39.5], [0, 60., 29.5], [0, 0, 1]])
    for i in range(count):
        w2c = np.eye(4); w2c[0, 3] = -0.05 * i
        rgb = np.zeros((60, 80, 3), np.uint8); rgb[..., 0] = 200; rgb[..., 1] = 100
        yield dict(depth=np.full((60, 80), 2.0, np.float32), processed_rgb=rgb, K=K, w2c=w2c), np.ones((60, 80), bool)


class VoxelFitTests(unittest.TestCase):
    def test_mesh_too_large_for_open3d_gets_coarser_voxels(self):
        tried = []
        def integrate(voxel_length):
            tried.append(voxel_length)
            if voxel_length < 1.5:
                raise TSDFTooLarge('too many blocks')
            return 'mesh'
        self.assertEqual(fitted_voxel_mesh(integrate, 1.0), ('mesh', 1.5625))
        self.assertEqual(tried, [1.0, 1.25, 1.5625])

    def test_mesh_that_fits_keeps_its_voxels(self):
        self.assertEqual(fitted_voxel_mesh(lambda voxel_length: 'mesh', 1.0), ('mesh', 1.0))


@unittest.skipUnless(HAS_OPEN3D, 'Open3D is only installed in the server geometry runtime')
class GpuMeshingTests(unittest.TestCase):
    def test_gpu_plane_matches_cpu_surface(self):
        import open3d as o3d
        device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'
        gpu = integrate_mesh_gpu(plane_frames(), .02, .08, 4.0, device=device)
        cpu = integrate_mesh(plane_frames(), .02, .08, 4.0)
        vertices = np.asarray(gpu.vertices)
        self.assertGreater(len(gpu.triangles), 100)
        self.assertLess(float(np.abs(vertices[:, 2] - 2.0).max()), .02)
        np.testing.assert_allclose(np.asarray(gpu.vertex_colors).mean(0), [200 / 255, 100 / 255, 0], atol=.02)
        self.assertLess(abs(len(gpu.vertices) - len(cpu.vertices)) / len(cpu.vertices), .35)


    def test_frame_that_contributes_no_depth_is_skipped(self):
        # Fusion masks a frame out completely when other frames own everything it saw; Open3D would abort the mesh.
        import open3d as o3d
        device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'
        one_pixel = np.zeros((60, 80), bool); one_pixel[1, 1] = True  # Open3D samples every 4th pixel: touches no block
        def frames():
            for k, (frame, mask) in enumerate(plane_frames()):
                yield frame, mask
                if k == 2:
                    yield frame, np.zeros_like(mask)
                    yield frame, one_pixel
        plain = integrate_mesh_gpu(plane_frames(), .02, .08, 4.0, device=device)
        mesh = integrate_mesh_gpu(frames(), .02, .08, 4.0, device=device)
        self.assertEqual((len(mesh.vertices), len(mesh.triangles)), (len(plain.vertices), len(plain.triangles)))

    def test_more_blocks_than_open3d_can_extract_are_refused(self):
        import open3d as o3d
        device = 'CUDA:0' if o3d.core.cuda.is_available() else 'CPU:0'
        with self.assertRaises(TSDFTooLarge):  # Open3D itself reads out of bounds and kills the process
            integrate_mesh_gpu(plane_frames(), .02, .08, 4.0, device=device, max_blocks=10)

if __name__ == '__main__':
    unittest.main()
