import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import yaml
from unittest.mock import patch

from room_reconstruction.pipeline_cli import (register_job, describe_plan, complete_job,
                                              apply_manual_review, main, process_server)
from room_reconstruction.pipeline_state import atomic_json,WaitingResources


class PipelineCLITests(unittest.TestCase):
    def test_process_server_downloads_completed_remote_bundle_without_restart(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); (root / 'outputs/jobs/job').mkdir(parents=True)
            job = dict(job_id='job', transport={'mode':'local'}, delivery_root='end_product')
            bundle = {'job_id':'job', 'status':'complete'}
            with patch('room_reconstruction.pipeline_cli.prepare_server'), \
                    patch('room_reconstruction.pipeline_cli.worker_state', return_value={'execution_status':'complete'}), \
                    patch('room_reconstruction.pipeline_cli.start_worker', side_effect=AssertionError('worker restarted')), \
                    patch('room_reconstruction.pipeline_cli.obtain_bundle', return_value=bundle):
                self.assertEqual(process_server(root, job), bundle)

    def test_registration_is_capture_specific_without_historical_frame_constants(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);(root/'configs').mkdir();(root/'raw_videos').mkdir()
            video=root/'raw_videos/new.MOV';video.write_bytes(b'new capture')
            config=root/'configs/machine.yaml';config.write_text(yaml.safe_dump(dict(profile='server',paths=dict(project_root='/server/project'),compute={})))
            profile=root/'configs/pipeline.yaml';profile.write_text(yaml.safe_dump(dict(processing={'target_fps':2},review={'required':True})))
            job=register_job(root,video,'fresh_job',config,profile,ssh_target='user@server')
            self.assertEqual(job['job_id'],'fresh_job');self.assertNotIn('302',json.dumps(job))
            self.assertIn('new.mov',job['input_video']);self.assertTrue(job['review']['required'])
            self.assertEqual(job['transport']['server_root'],'/server/project')
            self.assertIn('S09',describe_plan(job))
            self.assertEqual(job['layout_version'],2)
            self.assertTrue((root/'outputs/jobs/fresh_job/job.json').is_file())
            self.assertEqual(job['machine_config'],'outputs/jobs/fresh_job/config/machine.yaml')
            with self.assertRaises(FileExistsError):register_job(root,video,'fresh_job',config,profile,ssh_target='user@server')

    def test_register_refuses_a_profile_with_the_old_flow(self):
        for processing in (dict(global_alignment=True), dict(continuity=dict(enabled=True))):
            with self.subTest(processing=processing), TemporaryDirectory() as temporary:
                root=Path(temporary).resolve();(root/'configs').mkdir();(root/'raw_videos').mkdir()
                video=root/'raw_videos/new.MOV';video.write_bytes(b'new capture')
                config=root/'configs/machine.yaml';config.write_text(yaml.safe_dump(dict(profile='server',paths=dict(project_root='/srv'),compute={})))
                profile=root/'configs/pipeline.yaml';profile.write_text(yaml.safe_dump(dict(processing=processing,review={'required':True})))
                with self.assertRaisesRegex(ValueError,'Jalankan ulang'):
                    register_job(root,video,'new_job',config,profile,ssh_target='user@server')
                self.assertFalse((root/'outputs/jobs/new_job').exists())

    def test_plan_lists_hybrid_stages_and_no_global_alignment(self):
        plan=describe_plan(dict(job_id='j',input_sha256='a'*64,transport={'mode':'local'}))
        self.assertIn('S02T',plan);self.assertIn('S06H',plan);self.assertNotIn('S06G',plan)

    def test_loop_check_action_is_gone(self):
        with TemporaryDirectory() as temporary, patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                main(Path(temporary),['loop-check','--job-id','x','--decision','approved'])

    def _repackage_job(self, root, **status):
        directory = root / 'outputs/jobs/job'; directory.mkdir(parents=True)
        job = dict(job_id='job', layout_version=2, delivery_root='end_product', input_sha256='a' * 64)
        atomic_json(directory / 'job.json', job)
        atomic_json(directory / 'review-bundle.json', {'job_id': 'job', 'components': [{'id': 'main'}]})
        atomic_json(directory / 'job-status.json', dict(dict(execution_status='completed', review_status='pending'), **status))
        return job

    def test_repackage_rebuilds_delivery_from_stored_bundle(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); job = self._repackage_job(root)
            with patch('room_reconstruction.pipeline_delivery.verify_bundle') as verify, \
                    patch('room_reconstruction.pipeline_cli.complete_job', return_value=0) as complete:
                self.assertEqual(main(root, ['repackage', '--job-id', 'job']), 0)
            verify.assert_called_once()
            complete.assert_called_once()
            self.assertEqual(complete.call_args.args[1], job)
            self.assertEqual(complete.call_args.args[2], {'job_id': 'job', 'components': [{'id': 'main'}]})

    def test_process_server_rebuild_restarts_completed_worker(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); (root / 'outputs/jobs/job').mkdir(parents=True)
            job = dict(job_id='job', transport={'mode':'local'}, delivery_root='end_product')
            states = [{'execution_status':'complete', 'updated_at':'old'}, {'execution_status':'complete', 'updated_at':'new'}]
            with patch('room_reconstruction.pipeline_cli.prepare_server'), \
                    patch('room_reconstruction.pipeline_cli.worker_state', side_effect=states), \
                    patch('room_reconstruction.pipeline_cli.time.sleep'), \
                    patch('room_reconstruction.pipeline_cli.start_worker') as start, \
                    patch('room_reconstruction.pipeline_cli.obtain_bundle', return_value={'job_id':'job'}):
                self.assertEqual(process_server(root, job, rebuild=True), {'job_id':'job'})
            start.assert_called_once_with(job)

    def test_repackage_rebuild_reruns_server_stages(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); job = self._repackage_job(root)
            fresh = {'job_id': 'job', 'components': [{'id': 'main'}], 'tour_run': 'new'}
            with patch('room_reconstruction.pipeline_cli.process_server', return_value=fresh) as server, \
                    patch('room_reconstruction.pipeline_cli.complete_job', return_value=0) as complete:
                self.assertEqual(main(root, ['repackage', '--job-id', 'job', '--rebuild']), 0)
            server.assert_called_once()
            self.assertTrue(server.call_args.kwargs['rebuild'])
            self.assertEqual(complete.call_args.args[2], fresh)

    def test_repackage_rebuild_refuses_compacted_job(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); self._repackage_job(root)
            atomic_json(root / 'outputs/jobs/job/compaction/compaction-001.json', {'bytes': {'total': 1}})
            with patch('room_reconstruction.pipeline_cli.process_server', side_effect=AssertionError('rebuilt')):
                self.assertNotEqual(main(root, ['repackage', '--job-id', 'job', '--rebuild']), 0)

    def test_repackage_refuses_incomplete_or_decided_job(self):
        for status in ({'execution_status': 'running'}, {'review_status': 'passed'},
                       {'refinement_pending': {'review_file': 'x'}}, {'review_round': 1}):
            with self.subTest(status=status), TemporaryDirectory() as temporary:
                root = Path(temporary).resolve(); self._repackage_job(root, **status)
                with patch('room_reconstruction.pipeline_cli.complete_job', side_effect=AssertionError('repackaged')):
                    self.assertNotEqual(main(root, ['repackage', '--job-id', 'job']), 0)

    def test_repackage_refuses_changed_bundle_artifacts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve(); self._repackage_job(root)
            with patch('room_reconstruction.pipeline_delivery.verify_bundle', side_effect=ValueError('Bundle artifact checksum differs')), \
                    patch('room_reconstruction.pipeline_cli.complete_job', side_effect=AssertionError('repackaged')):
                self.assertNotEqual(main(root, ['repackage', '--job-id', 'job']), 0)

    def test_unsafe_identity_rejected_before_outputs(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            with self.assertRaises(ValueError):register_job(root,root/'video','../escape',root/'machine',root/'profile',ssh_target='user@server')
            self.assertFalse((root/'outputs').exists())

    def test_processing_finishes_with_manual_review_pending_without_agent_call(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();directory=root/'outputs/job';directory.mkdir(parents=True)
            product=root/'end_product/part2/job/v001';product.mkdir(parents=True)
            image=root/'qa.png';image.write_bytes(b'QA evidence')
            job=dict(job_id='job',delivery_root='end_product/part2',review={'provider':'manual'},processing={})
            bundle=dict(job_id='job',components=[{'id':'main'}],coverage={'attempted':3,'processed':3,'gaps':[]},qa=['qa.png'])
            with patch('room_reconstruction.pipeline_delivery.make_delivery',return_value=product), \
                 patch('room_reconstruction.pipeline_cli.browser_qa',return_value=({'passed':True},[])), \
                 patch('subprocess.Popen',side_effect=AssertionError('Automatic agent prohibited')):
                self.assertEqual(complete_job(root,job,bundle),0)
            state=json.loads((directory/'job-status.json').read_text())
            self.assertEqual(state['review_status'],'pending')
            self.assertTrue((root/state['review_input']).is_file())
            progress=json.loads((directory/'controller-progress.json').read_text())
            self.assertEqual(progress['phase'],'awaiting_review')
            self.assertIn('updated_at',progress)

    def test_manual_refinement_resumes_after_resource_wait_without_reapplying_review(self):
        from room_reconstruction.pipeline_delivery import finalize_delivery,review_packet
        from room_reconstruction.pipeline_review import prepare_manual_review
        with TemporaryDirectory() as temporary:
            root=Path(temporary).resolve();directory=root/'outputs/job';directory.mkdir(parents=True)
            product=root/'end_product/part2/job/v001';product.mkdir(parents=True)
            (product/'mesh.glb').write_bytes(b'reviewed geometry');(root/'qa.png').write_bytes(b'actual evidence')
            job=dict(job_id='job',delivery_root='end_product/part2',processing={'max_candidates_per_round':1},review={'provider':'manual'})
            atomic_json(directory/'job.json',job)
            bundle=dict(schema_version=1,job_id='job',input_sha256='a'*64,components=[{'id':'main'}],
                audit_run='audit',camera_run='camera',tour_run='tour',artifacts=[],qa=['qa.png'],
                qa_component_evidence={'main':{'complete':True}},coverage={'attempted':3,'processed':3,'gaps':[]},
                trajectory_run='trajectory',hybrid=dict(place_run='place',bridges_run='bridges',fuse_run='fuse',overview='qa.png',
                    qa=dict(path_breaks=0,low_detail_frames=0,unverified_share=0.,stacking=.01,floaters_p90=.02,demoted=[])))
            bundle['failed_components']=[dict(id='small_rejected_map',stage='S03_camera',reason='Too few observations')]
            atomic_json(directory/'review-bundle.json',bundle)
            finalize_delivery(root,product,bundle,None,None,pending=True)
            packet=review_packet(root,directory,bundle,product);packet['baseline_bundle_file']='outputs/job/review-bundle.json'
            location=prepare_manual_review(root,directory,packet);indexed=json.loads(location.read_text())
            atomic_json(directory/'job-status.json',dict(execution_status='completed',review_status='pending',review_input=str(location.relative_to(root))))
            result=dict(schema_version=1,job_id='job',review_round=0,review_input_sha256=indexed['review_input_sha256'],
                decision='refine',quality_status='unassessed',summary='Compare wall surfaces',
                findings=[dict(id='F1',severity='minor',component_id='world',time_range_seconds=[0,1],evidence=['qa.png'],
                    observation='Small wall holes',hypothesis='Sparse support',confidence='medium',action='compare_filter_candidates')],
                refinement_requests=[dict(finding_id='F1',start_stage='S06',action='compare_filter_candidates')],
                required_user_actions=[],scale_status='relative',full_room_reconstruction_complete=False,selected_candidate_id='baseline')
            result_file=directory/'manual.json';atomic_json(result_file,result)
            with patch('room_reconstruction.pipeline_cli.process_server',side_effect=WaitingResources('Insufficient RAM')):
                self.assertEqual(main(root,['apply-review','--job-id','job','--review-file',str(result_file)]),75)
            waiting=json.loads((directory/'job-status.json').read_text())
            self.assertEqual(waiting['execution_status'],'waiting_resources')
            self.assertIn('refinement_pending',waiting)
            reviewed_versions=list((root/'end_product/part2/job').glob('v*'))
            candidate_dir=root/'outputs/job_r1c1';candidate_product=root/'end_product/part2/job_r1c1/v001'
            candidate_product.mkdir(parents=True);(candidate_product/'mesh.glb').write_bytes(b'candidate geometry')
            candidate_bundle=dict(bundle,job_id='job_r1c1')
            with patch('room_reconstruction.pipeline_cli.process_server',return_value=candidate_bundle), \
                 patch('room_reconstruction.pipeline_delivery.make_delivery',return_value=candidate_product), \
                 patch('room_reconstruction.pipeline_cli.browser_qa',return_value=({'passed':True},[])), \
                 patch('subprocess.Popen',side_effect=AssertionError('Automatic agent prohibited')):
                self.assertEqual(main(root,['resume','--job-id','job']),0)
            state=json.loads((directory/'job-status.json').read_text())
            self.assertEqual(state['execution_status'],'completed');self.assertEqual(state['review_status'],'pending')
            self.assertNotIn('refinement_pending',state)
            self.assertEqual(len(list((root/'end_product/part2/job').glob('v*'))),len(reviewed_versions))
            next_packet=json.loads((root/state['review_input']).read_text())
            self.assertEqual(next_packet['review_round'],1);self.assertIn('filter_stricter',next_packet['candidates'])
            candidate_job=json.loads((candidate_dir/'job.json').read_text())
            self.assertEqual(candidate_job['reuse'].get('failed_components'),bundle['failed_components'])
            self.assertEqual(candidate_job['reuse']['trajectory_run'],'trajectory')
            self.assertEqual(candidate_job['reuse']['hybrid'],bundle['hybrid'])


class CompactCommandTests(unittest.TestCase):
    def setUp(self):
        from room_reconstruction.pipeline_layout import create_job_dir, reserve_run
        from room_reconstruction.provenance import sha256_file
        self.temp = TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve(); self.directory = create_job_dir(self.root, 'job')
        self.job = dict(job_id='job', layout_version=2, delivery_root='end_product', transport={'mode': 'local'})
        atomic_json(self.directory / 'job.json', self.job)
        run = reserve_run(self.root, self.directory, 'S06_surface_main', 'job_S06_A001'); run.mkdir(parents=True)
        (run / 'strict.ply').write_bytes(b'p' * 40); (run / 'strict.glb').write_bytes(b'g' * 20)
        self.ply = run / 'strict.ply'
        atomic_json(self.directory / 'stages.json', {'S06_surface_main': [dict(run_id=run.name, status='passed',
            artifacts={n: sha256_file(run / n) for n in ('strict.ply', 'strict.glb')})]})
        atomic_json(self.directory / 'job-status.json', dict(execution_status='completed', review_status='pending'))
        (self.root / 'end_product/job').mkdir(parents=True); (self.root / 'end_product/job/latest.json').write_text('{}')

    def test_compact_requires_completed_delivered_job(self):
        from room_reconstruction.pipeline_cli import compact_job
        message = 'Compact requires a completed, delivered job'
        atomic_json(self.directory / 'job-status.json', dict(execution_status='running'))
        with self.assertRaisesRegex(ValueError, message): compact_job(self.root, self.job, dry_run=True)
        atomic_json(self.directory / 'job-status.json', dict(execution_status='completed', refinement_pending={'x': 1}))
        with self.assertRaisesRegex(ValueError, message): compact_job(self.root, self.job, dry_run=True)
        atomic_json(self.directory / 'job-status.json', dict(execution_status='completed'))
        (self.root / 'end_product/job/latest.json').unlink()
        with self.assertRaisesRegex(ValueError, message): compact_job(self.root, self.job, dry_run=True)
        self.assertTrue(self.ply.is_file())

    def test_compact_dry_run_returns_plan_without_changes(self):
        from room_reconstruction.pipeline_cli import compact_job
        plan = compact_job(self.root, self.job, dry_run=True)
        self.assertEqual(plan['bytes']['total'], 40); self.assertTrue(self.ply.is_file())
        self.assertFalse((self.directory / 'compaction').exists())

    def test_compact_syncs_code_before_running_on_server(self):
        from room_reconstruction.pipeline_cli import compact_job
        job = dict(self.job, transport={'mode': 'ssh', 'ssh_target': 'user@server', 'server_root': '/srv/archicon'})
        calls = []
        with patch('room_reconstruction.pipeline_cli._sync', side_effect=lambda *a, **k: calls.append('sync')), \
                patch('room_reconstruction.pipeline_cli.remote_call',
                      side_effect=lambda *a: calls.append('remote') or json.dumps({'bytes': {'total': 0}})):
            compact_job(self.root, job, dry_run=True)
        self.assertEqual(calls, ['sync', 'remote'])

    def test_compact_writes_record_and_cli_prints_it(self):
        from io import StringIO
        with patch('sys.stdout', new=StringIO()) as out:
            self.assertEqual(main(self.root, ['compact', '--job-id', 'job']), 0)
        printed = json.loads(out.getvalue())
        self.assertEqual(printed['record_path'], 'outputs/jobs/job/compaction/compaction-001.json')
        self.assertTrue((self.root / printed['record_path']).is_file()); self.assertFalse(self.ply.exists())


if __name__=='__main__':unittest.main()
