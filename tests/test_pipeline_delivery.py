import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from room_reconstruction import pipeline_delivery
from room_reconstruction.pipeline_delivery import verify_bundle,finalize_delivery,clone_delivery,make_delivery,review_packet
from unittest.mock import patch
from room_reconstruction.provenance import sha256_file


class DeliveryTests(unittest.TestCase):
    def test_delivery_copies_global_mesh_and_global_floorplan(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); export = root/'outputs/tour'; export.mkdir(parents=True)
            (export/'tour-data.json').write_text('{"components":[]}')
            evidence = export/'alignment.json'; evidence.write_text('{"status":"aligned_partial"}')
            mesh = export/'architecture.glb'; mesh.write_bytes(b'verified candidate mesh')
            (export/'architecture-floorplan.svg').write_text('<svg/>')
            bundle = dict(job_id='job', tour_run='tour', components=[], coverage=dict(processed=12),
                global_architecture=dict(status='aligned_partial', component=dict(mesh=str(mesh.relative_to(root))),
                    aligned_components=['main', 'b'], fallback_components=['c'], alignment=str(evidence.relative_to(root))))
            with patch('room_reconstruction.pipeline_delivery.subprocess.run') as build:
                build.return_value.returncode = 0
                delivery = make_delivery(root, root/'outputs/jobs/job', bundle)
            self.assertEqual((delivery/'mesh/architecture.glb').read_bytes(), mesh.read_bytes())
            self.assertTrue((delivery/'denah/architecture.svg').exists())
    def test_delivery_includes_global_diagnostics_without_claiming_complete_building(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); export = root / 'outputs/tour'; export.mkdir(parents=True)
            (export/'tour-data.json').write_text('{"components":[]}')
            evidence = root / 'outputs/alignment.json'; evidence.write_text('{"status":"no_alignment"}')
            bundle = dict(job_id='job', tour_run='tour', components=[], coverage=dict(processed=0),
                global_architecture=dict(status='no_alignment', component=None, aligned_components=['main'],
                    fallback_components=['b'], alignment=str(evidence.relative_to(root))))
            with patch('room_reconstruction.pipeline_delivery.subprocess.run') as build:
                build.return_value.returncode = 0
                delivery = make_delivery(root, root/'outputs/jobs/job', bundle)
            self.assertEqual((delivery/'reports/global-alignment.json').read_text(), evidence.read_text())
            self.assertFalse((delivery/'mesh/architecture.glb').exists())
            manifest = finalize_delivery(root, delivery, bundle, None, None, pending=True)
            self.assertFalse(manifest['full_room_reconstruction_complete'])
            self.assertEqual(manifest['global_architecture']['status'], 'no_alignment')

    def test_delivery_copies_topdown_maps(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); export = root/'outputs/tour'; export.mkdir(parents=True)
            (export/'tour-data.json').write_text(json.dumps(dict(components=[dict(id='main', floorplan=dict(topdown_file='main-topdown.png'))])))
            (export/'main-topdown.png').write_bytes(b'local map')
            evidence = export/'alignment.json'; evidence.write_text('{"status":"aligned_partial"}')
            mesh = export/'architecture.glb'; mesh.write_bytes(b'mesh')
            (export/'main.glb').write_bytes(b'local mesh')
            (export/'architecture-topdown.png').write_bytes(b'combined map')
            bundle = dict(job_id='job', tour_run='tour', components=[dict(id='main', mesh=str((export/'main.glb').relative_to(root)))],
                coverage=dict(processed=12), global_architecture=dict(status='aligned_partial',
                    component=dict(mesh=str(mesh.relative_to(root))), aligned_components=['main'], fallback_components=[],
                    alignment=str(evidence.relative_to(root))))
            with patch('room_reconstruction.pipeline_delivery.subprocess.run') as build:
                build.return_value.returncode = 0
                delivery = make_delivery(root, root/'outputs/jobs/job', bundle)
            self.assertEqual((delivery/'denah/main-topdown.png').read_bytes(), b'local map')
            self.assertEqual((delivery/'denah/architecture-topdown.png').read_bytes(), b'combined map')

    def test_review_clone_supports_new_job_delivery_without_touching_part1(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();source=root/'end_product/capture/v001';source.mkdir(parents=True)
            (source/'index.html').write_bytes(b'exact reviewed product')
            copied=clone_delivery(root,source,'capture',delivery_root='end_product')
            self.assertEqual(copied,root/'end_product/capture/v002')
            self.assertEqual((copied/'index.html').read_bytes(),b'exact reviewed product')
            with self.assertRaises(ValueError):clone_delivery(root,source,'part1',delivery_root='end_product')

    def test_bundle_rejects_modified_artifact_and_path_escape(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);p=root/'file.txt';p.write_text('actual')
            bundle=dict(schema_version=1,input_sha256='video',components=[],artifacts=[dict(file='file.txt',sha256=sha256_file(p),size_bytes=6)])
            verify_bundle(root,bundle,input_sha256='video')
            p.write_text('changed')
            with self.assertRaises(ValueError):verify_bundle(root,bundle,input_sha256='video')
            bundle['artifacts'][0]['file']='../outside'
            with self.assertRaises(ValueError):verify_bundle(root,bundle,input_sha256='video')

    def test_global_references_must_be_part_of_verified_artifact_inventory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary); (root/'private.txt').write_text('not a product')
            bundle = dict(schema_version=1, input_sha256='video', artifacts=[],
                          global_architecture=dict(alignment='private.txt', component=None))
            with self.assertRaisesRegex(ValueError, 'Global artifact'):
                verify_bundle(root, bundle, input_sha256='video')

    def test_unreviewed_delivery_never_claims_acceptance(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);p=root/'end_product/part2/job/v001';p.mkdir(parents=True)
            (p/'index.html').write_text('<html>offline bundle</html>')
            bundle=dict(job_id='job',coverage=dict(attempted=10,processed=8,gaps=['f1','f2'],full_room_reconstruction_complete=False))
            finalize_delivery(root,p,bundle,None,None)
            m=json.loads((p/'manifest.json').read_text())
            self.assertEqual(m['review_status'],'unavailable');self.assertEqual(m['quality_status'],'unassessed')
            with self.assertRaises(FileExistsError):finalize_delivery(root,p,bundle,None,None)



def hybrid_fixture(root):
    """Tour run with the one fused world, its fuse run and a bundle naming both."""
    export = root/'outputs/tour'; export.mkdir(parents=True)
    (export/'tour-data.json').write_text(json.dumps(dict(components=[dict(id='world', floorplan=dict(
        svg_file='world-floorplan.svg', topdown_file='world-topdown.png'))])))
    (export/'world-floorplan.svg').write_text('<svg/>'); (export/'world-floorplan.png').write_bytes(b'plan')
    (export/'world-topdown.png').write_bytes(b'map')
    fuse = root/'outputs/fuse'; fuse.mkdir(parents=True)
    for name, data in (('world.glb', b'fused world'), ('report.json', b'{"stage": "hybrid_fusion"}'), ('overview.png', b'png'),
                       ('render-manifest.json', b'{}')):
        (fuse/name).write_bytes(data)
    (fuse/'undistorted').mkdir(); (fuse/'undistorted/cameras.json').write_text('{}')
    local = root/'outputs/render/room-full.glb'; local.parent.mkdir(parents=True); local.write_bytes(b'local area')
    (root/'outputs/render/overview.png').write_bytes(b'local png')
    rel = lambda p: str(p.relative_to(root))
    world = dict(id='world', name='Satu dunia', source_component_ids=['main'], mesh=rel(fuse/'world.glb'),
                 cameras=rel(fuse/'undistorted/cameras.json'), render_manifest=rel(fuse/'render-manifest.json'))
    bundle = dict(schema_version=1, job_id='job', input_sha256='video', tour_run='tour', components=[dict(id='main', mesh=rel(local))],
                  coverage=dict(attempted=4, processed=3, gaps=['f3']), qa=[rel(root/'outputs/render/overview.png')],
                  hybrid=dict(component=world, report=rel(fuse/'report.json'), overview=rel(fuse/'overview.png'),
                              qa=dict(path_breaks=1, low_detail_frames=0, unverified_share=.02, stacking=.01, floaters_p90=.03,
                                      demoted=[])))
    bundle['artifacts'] = [dict(file=rel(p), sha256=sha256_file(p), size_bytes=p.stat().st_size)
                           for p in [fuse/'world.glb', fuse/'report.json', fuse/'overview.png', fuse/'render-manifest.json',
                                     fuse/'undistorted/cameras.json', local]]
    return bundle


def built(size):
    def run(argv, **kwargs):
        output = Path(argv[argv.index('--output') + 1]); output.write_bytes(b'x' * size)
        return unittest.mock.Mock(returncode=0)
    return run


class HybridDeliveryTests(unittest.TestCase):
    def test_hybrid_delivery_ships_only_the_world(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); bundle = hybrid_fixture(root)
            with patch('room_reconstruction.pipeline_delivery.subprocess.run', side_effect=built(100)):
                delivery = make_delivery(root, root/'outputs/jobs/job', bundle)
            self.assertTrue((delivery/'mesh/world.glb').is_file())
            self.assertEqual(sorted(p.name for p in (delivery/'mesh').iterdir()), ['world.glb'])
            self.assertTrue((delivery/'reports/hybrid-fusion.json').is_file())
            self.assertEqual(sorted(p.name for p in (delivery/'denah').iterdir()), ['world-topdown.png', 'world.png', 'world.svg'])
            manifest = finalize_delivery(root, delivery, bundle, None, None, pending=True)
            self.assertEqual(manifest['hybrid'], bundle['hybrid']['qa'])
            readme = (delivery/'README.md').read_text()
            self.assertIn('Satu dunia', readme); self.assertNotIn('Komponen tetap terpisah', readme)

    def test_html_over_budget_is_refused(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); bundle = hybrid_fixture(root)
            with patch.object(pipeline_delivery, 'BUDGET', 10), \
                    patch('room_reconstruction.pipeline_delivery.subprocess.run', side_effect=built(100)):
                with self.assertRaisesRegex(RuntimeError, '100 MB'):
                    make_delivery(root, root/'outputs/jobs/job', bundle)

    def test_review_packet_carries_world_qa_and_render(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); bundle = hybrid_fixture(root)
            with patch('room_reconstruction.pipeline_delivery.subprocess.run', side_effect=built(100)):
                delivery = make_delivery(root, root/'outputs/jobs/job', bundle)
            packet = review_packet(root, root/'outputs/jobs/job', bundle, delivery)
            self.assertEqual(packet['component_ids'], ['world'])
            self.assertEqual(packet['hybrid_qa']['path_breaks'], 1)
            self.assertEqual(packet['evidence'][0], bundle['hybrid']['overview'])
            self.assertNotIn('Separate components are not spatially aligned.', packet['limitations'])

    def test_world_references_must_be_part_of_verified_artifact_inventory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); bundle = hybrid_fixture(root)
            verify_bundle(root, bundle, input_sha256='video')
            bundle['artifacts'] = [a for a in bundle['artifacts'] if not a['file'].endswith('report.json')]
            with self.assertRaisesRegex(ValueError, 'World artifact'):
                verify_bundle(root, bundle, input_sha256='video')

if __name__=='__main__':unittest.main()
