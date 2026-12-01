import importlib.util
import unittest

import numpy as np

HAS_SCIPY = importlib.util.find_spec('scipy') is not None
HAS_OPEN3D = importlib.util.find_spec('open3d') is not None


def two_quads_and_fan():
    """Two separate unit quads (2 triangles each) plus a 3-triangle fan sharing one edge (non-manifold)."""
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                         [5, 0, 0], [6, 0, 0], [6, 1, 0], [5, 1, 0],
                         [9, 0, 0], [10, 0, 0], [9.5, 1, 0], [9.5, -1, 0], [9.5, 0, 1]], float)
    triangles = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [8, 9, 10], [9, 8, 11], [8, 9, 12]])
    return vertices, triangles


@unittest.skipUnless(HAS_SCIPY, 'scipy is only installed in the server geometry runtime')
class MeshTopologyTests(unittest.TestCase):
    def test_counts_components_edges_and_area(self):
        from room_reconstruction.meshing import mesh_topology
        vertices, triangles = two_quads_and_fan()
        stats = mesh_topology(vertices, triangles)
        self.assertEqual(stats['component_count'], 3)
        self.assertEqual(stats['largest_component_triangle_counts'], [3, 2, 2])
        self.assertEqual(stats['nonmanifold_edge_count'], 1)
        self.assertAlmostEqual(stats['component_surface_area_sum'], 3.5)  # two unit quads + three half-unit triangles

    @unittest.skipUnless(HAS_OPEN3D, 'Open3D is only installed in the server geometry runtime')
    def test_matches_open3d_on_a_closed_box_and_its_open_variant(self):
        import open3d as o3d
        from room_reconstruction.meshing import mesh_topology
        box = o3d.geometry.TriangleMesh.create_box()
        for mesh in (box, o3d.geometry.TriangleMesh(box.vertices, o3d.utility.Vector3iVector(np.asarray(box.triangles)[:-2]))):
            stats = mesh_topology(np.asarray(mesh.vertices), np.asarray(mesh.triangles))
            _, counts, areas = mesh.cluster_connected_triangles()
            self.assertEqual(stats['component_count'], len(counts))
            self.assertAlmostEqual(stats['component_surface_area_sum'], float(sum(areas)), places=6)
            self.assertEqual(stats['nonmanifold_edge_count'], len(mesh.get_non_manifold_edges(allow_boundary_edges=True)))
            self.assertEqual(stats['boundary_or_nonmanifold_edge_count'], len(mesh.get_non_manifold_edges(allow_boundary_edges=False)))


if __name__ == '__main__':
    unittest.main()
