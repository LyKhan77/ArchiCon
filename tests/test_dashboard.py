"""User-visible dashboard contracts; no GPU computation or external service."""
import http.client
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from room_reconstruction.dashboard_service import DashboardService, BusyError
from room_reconstruction.dashboard_http import make_server
from room_reconstruction.dashboard_snapshot import snapshot
from room_reconstruction.pipeline_state import atomic_json


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        (self.root/'configs').mkdir();(self.root/'raw_videos').mkdir()
        (self.root/'configs/paths.local.yaml').write_text('server:\n  ssh_target: user@host\n')
        (self.root/'configs/paths.server.yaml').write_text('profile: server\npaths:\n  project_root: /server/project\ncompute: {}\n')
        (self.root/'configs/pipeline.yaml').write_text('processing: {}\nreview:\n  required: true\ndelivery:\n  root: end_product\n')
        self.video=self.root/'raw_videos/source.MOV';self.video.write_bytes(b'video bytes')
        self.controller=self.root/'fake_controller.py'
        self.controller.write_text('''import os,sys,time,json
from pathlib import Path
fd=int(sys.argv[sys.argv.index('--lock-fd')+1]);os.fstat(fd)
jid=sys.argv[sys.argv.index('--job-id')+1]
p=Path('outputs/jobs')/jid/'job-status.json'
time.sleep(.7)
p.write_text(json.dumps({'execution_status':'completed','review_status':'pending','quality_status':'unassessed'}))
''')
        self.service=DashboardService(self.root,python=sys.executable,controller=self.controller,max_upload_bytes=1024)

    def job(self,jid='existing',legacy=False):
        p=self.root/('outputs' if legacy else 'outputs/jobs')/jid
        atomic_json(p/'job.json',{'job_id':jid,'title':'Interior','input_sha256':'abc','local_input_video':'raw_videos/source.MOV','transport':{'mode':'local','server_root':str(self.root)}})
        atomic_json(p/'job-status.json',{'execution_status':'completed','review_status':'pending','quality_status':'unassessed','scale_status':'relative','coverage':{'attempted':8,'processed':7,'gaps':['f8']}})
        return p

    def review_job(self, jid='existing'):
        directory=self.job(jid)
        review_dir=directory/'review/round_00/request_001';review_dir.mkdir(parents=True)
        packet={
            'schema_version':1,'job_id':jid,'scope':None,'review_round':0,
            'component_ids':['main'],'coverage':{'attempted':8,'processed':7,'gaps':['f8'],
                                                  'full_room_reconstruction_complete':False},
            'scale_status':'relative','failed_components':[],
            'evidence':['outputs/jobs/'+jid+'/qa/v001/overview.png'],
            'delivery':'end_product/'+jid+'/v001','candidate_ids':['baseline'],
            'candidates':{},'limitations':['Relative units; no measured reference.'],
            'baseline_bundle_file':'outputs/jobs/'+jid+'/review-bundle.json',
            'review_input_sha256':'fixture',
        }
        atomic_json(review_dir/'review-input.json',packet)
        state=json.loads((directory/'job-status.json').read_text())
        state['review_input']=str((review_dir/'review-input.json').relative_to(self.root))
        atomic_json(directory/'job-status.json',state)
        return directory,review_dir

    def test_review_session_exposes_safe_summary(self):
        directory,review_dir=self.review_job()
        qa=directory/'qa/v001';qa.mkdir(parents=True);(qa/'overview.png').write_bytes(b'preview')
        result=self.service.review_session('existing')
        self.assertTrue(result['available']);self.assertFalse(result['applied'])
        self.assertEqual(result['coverage']['gaps'],['f8'])
        self.assertEqual(result['component_count'],1)
        self.assertIn('outputs/jobs/existing/qa/v001/overview.png',result['evidence'])

    def test_dashboard_review_mapping_requires_reason_and_writes_schema_payload(self):
        directory,review_dir=self.review_job()
        with self.assertRaises(ValueError):self.service.apply_dashboard_review('existing','reject',' ')
        with patch('room_reconstruction.pipeline_cli.apply_manual_review',return_value=0) as apply:
            result=self.service.apply_dashboard_review('existing','reject','Geometry has large holes')
        self.assertEqual(result['decision'],'needs_capture');self.assertEqual(result['quality_status'],'needs_capture')
        payload=json.loads((review_dir/'manual.json').read_text())
        self.assertEqual(payload['decision'],'needs_capture');self.assertEqual(payload['summary'],'Geometry has large holes')
        self.assertFalse(payload['full_room_reconstruction_complete']);apply.assert_called_once()

    def test_dashboard_accept_with_gaps_maps_to_partial_quality(self):
        directory,review_dir=self.review_job()
        with patch('room_reconstruction.pipeline_cli.apply_manual_review',return_value=0):
            result=self.service.apply_dashboard_review('existing','accept','Usable for exploration')
        self.assertEqual(result['decision'],'accept');self.assertEqual(result['quality_status'],'accepted_partial')

    def test_upload_commits_only_complete_stream_and_lists_video(self):
        result=self.service.save_upload(io.BytesIO(b'123456'),6,'phone.MOV')
        self.assertEqual((self.root/result['path']).read_bytes(),b'123456')
        self.assertIn(result['path'],[v['path'] for v in self.service.inputs()])
        with self.assertRaises(ValueError):self.service.save_upload(io.BytesIO(b'12'),6,'phone.MOV')
        self.assertFalse(list((self.root/'raw_videos/uploads').rglob('*.part')))
        with self.assertRaises(ValueError):self.service.save_upload(io.BytesIO(b'x'),1025,'phone.MOV')
        with self.assertRaises(ValueError):self.service.save_upload(io.BytesIO(b'x'),1,'bad.html')

    def test_launch_lock_survives_new_service_and_releases_when_child_finishes(self):
        job=self.service.start_job('raw_videos/source.MOV','new_001')
        self.assertEqual(job['job_id'],'new_001')
        other=DashboardService(self.root,python=sys.executable,controller=self.controller)
        self.assertTrue(other.control()['busy'])
        with self.assertRaises(BusyError):other.start_job('raw_videos/source.MOV','new_002')
        self.assertFalse((self.root/'outputs/jobs/new_002').exists())
        deadline=time.monotonic()+5
        while other.control()['busy'] and time.monotonic()<deadline:time.sleep(.05)
        self.assertFalse(other.control()['busy'])
        self.assertEqual(other.job_view('new_001')['execution_status'],'completed')
        with self.assertRaises(FileExistsError):other.start_job('raw_videos/source.MOV','new_001')

    def test_unsafe_inputs_ids_and_symlinks_rejected(self):
        for path,jid in [('../outside.MOV','safe'),('raw_videos/source.MOV','../oops'),('raw_videos/source.MOV','part1')]:
            with self.assertRaises((ValueError,FileNotFoundError)):self.service.start_job(path,jid)
        (self.root/'raw_videos/linked.MOV').symlink_to(self.video)
        with self.assertRaises(ValueError):self.service.input_file('raw_videos/linked.MOV')

    def test_new_and_legacy_jobs_are_read_without_quality_acceptance(self):
        self.job();self.job('legacy',legacy=True)
        self.assertEqual({j['job_id'] for j in self.service.jobs()},{'existing','legacy'})

    def test_start_job_passes_single_room_scope_and_job_view_exposes_it(self):
        with patch('room_reconstruction.dashboard_service.register_job') as register:
            register.side_effect=lambda *args, **kwargs: atomic_json(
                self.root/'outputs/jobs/workshop_001/job.json',
                {'job_id':'workshop_001','scope':kwargs['scope']})
            with patch.object(self.service, '_launch', return_value={'job_id':'workshop_001'}):
                self.service.start_job('raw_videos/source.MOV','workshop_001',scope={
                    'kind':'single_room','name':'Workshop'})
            self.assertEqual(register.call_args.kwargs['scope']['kind'],'single_room')
            atomic_json(self.root/'outputs/jobs/workshop_001/job-status.json',
                        {'execution_status':'queued','review_status':'pending','quality_status':'unassessed'})
            view=self.service.job_view('workshop_001')
            self.assertEqual(view['scope']['name'],'Workshop')
    def test_snapshot_omits_huge_specs_bounds_logs_and_ignores_partial_event(self):
        p=self.job();atomic_json(p/'stages.json',{'S03_camera':[{'run_id':'r1','status':'passed','spec':{'big':'x'*10000},'artifacts':{'big':'hash'},'elapsed_seconds':2}]})
        (p/'logs').mkdir();(p/'logs/r1.log').write_text('x'*50000)
        (p/'events.jsonl').write_text('{incomplete')
        atomic_json(self.root/'outputs/r1/report.json',{'selected_frame_count':8,'accepted_union_count':7,'missing_frame_ids':['f8']})
        result=snapshot(self.root,'existing')
        self.assertEqual(result['stages'][0]['stage'],'S03_camera')
        self.assertNotIn('spec',json.dumps(result));self.assertLess(len(result['log']),25000)
        self.assertEqual(result['coverage']['processed'],7)

    def audit_run(self, p, cameras=None):
        stages={'S02_audit':[{'run_id':'r0','status':'passed'}]}
        if cameras:stages['S03_camera']=[cameras]
        atomic_json(p/'stages.json',stages)
        frames=[{'frame_id':f'f{i}','timestamp_seconds':i*0.5,'low_sharpness_relative':i in (2,3),'mean_luma':140.0,
                 'bright_fraction':0.0,'motion_score':0.01,'thumbnail_path':f'review/thumbnails/frame_{i:06d}.jpg'} for i in range(6)]
        atomic_json(self.root/'outputs/r0/frame_manifest.json',{'frames':frames})
        atomic_json(self.root/'outputs/r0/audit_report.json',{'duration_seconds':3.0,'scope':{}})
        thumb=self.root/'outputs/r0/review/thumbnails/frame_000003.jpg';thumb.parent.mkdir(parents=True);thumb.write_bytes(b'jpg')

    def test_snapshot_capture_quality_risk_mode_before_cameras(self):
        self.audit_run(self.job())
        report=snapshot(self.root,'existing')['capture_quality']
        self.assertEqual(report['status'],'risk');self.assertEqual(report['range_seconds'],[0.0,3.0])
        self.assertEqual(len(report['segments']),1)
        self.assertEqual(report['segments'][0]['thumbnail_path'],'outputs/r0/review/thumbnails/frame_000003.jpg')
        (self.root/'outputs/r0/review/thumbnails/frame_000003.jpg').unlink()
        self.assertIsNone(snapshot(self.root,'existing')['capture_quality']['segments'][0]['thumbnail_path'])

    def test_snapshot_capture_quality_confirmed_after_cameras(self):
        self.audit_run(self.job(),{'run_id':'r1','status':'passed'})
        atomic_json(self.root/'outputs/r1/report.json',{'selected_frame_count':6,'accepted_union_count':5,'missing_frame_ids':['f4']})
        report=snapshot(self.root,'existing')['capture_quality']
        self.assertEqual(report['status'],'confirmed');self.assertEqual(report['frames_usable'],5)

    def test_snapshot_capture_quality_ignores_failed_camera_without_report(self):
        self.audit_run(self.job(),{'run_id':'r1','status':'failed'})
        self.assertEqual(snapshot(self.root,'existing')['capture_quality']['status'],'risk')

    def test_snapshot_capture_quality_absent_before_audit(self):
        self.job()
        self.assertIsNone(snapshot(self.root,'existing')['capture_quality'])

    def saved_report(self,p,thumbnail):
        segment={'start_seconds':1.0,'end_seconds':3.0,'duration_seconds':2.0,'status':'gap','frames':4,
                 'reasons':{'blur':4,'dark':0,'bright':0,'fast':0},'primary_reason':'blur','severity':'sedang',
                 'rerecord':True,'guidance':'g','thumbnail_path':thumbnail}
        report={'schema_version':1,'status':'confirmed','range_seconds':[0.0,5.0],'frames_total':10,'frames_usable':6,
                'usable_percent':60.0,'segments':[segment],'rerecord_count':1,'limitations':['a','b']}
        atomic_json(p/'dashboard-snapshot.json',{'updated_at':'2026-01-01T00:00:00+00:00','stages':[],'capture_quality':report})

    def test_capture_report_html_requires_report_and_rejects_outside_thumbnails(self):
        p=self.job()
        with self.assertRaises(ValueError):self.service.capture_report_html('existing')
        self.saved_report(p,'configs/paths.server.yaml')
        page=self.service.capture_report_html('existing')
        self.assertNotIn('ssh_target',page);self.assertNotIn('project_root',page)
        thumb=p/'qa/live/t.jpg';thumb.parent.mkdir(parents=True);thumb.write_bytes(b'jpg')
        self.saved_report(p,str(thumb.relative_to(self.root)))
        self.assertIn('data:image/jpeg;base64,',self.service.capture_report_html('existing'))
        self.assertEqual(self.service.job_view('existing')['capture_quality']['rerecord_count'],1)

    def test_refresh_rewrites_capture_thumbnails_and_writes_qa_json(self):
        p=self.job();job=json.loads((p/'job.json').read_text())
        job['transport']={'mode':'ssh','ssh_target':'user@host','server_root':'/remote'};atomic_json(p/'job.json',job)
        good='outputs/jobs/existing/stages/S02_audit/r0/review/thumbnails/frame_000001.jpg'
        live={'updated_at':'2026-01-01T00:00:00+00:00','stages':[],'previews':[],
              'capture_quality':{'status':'risk','segments':[{'thumbnail_path':good},{'thumbnail_path':'../escape.jpg'},{'thumbnail_path':None}]}}
        calls=[]
        def run(args,**kwargs):
            calls.append(args)
            if args[0]=='ssh':return subprocess.CompletedProcess(args,0,json.dumps(live),'')
            listing=next(a for a in args if a.startswith('--files-from='))[len('--files-from='):]
            for rel in Path(listing).read_text().split():
                dest=Path(args[-1])/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(b'jpg')
            return subprocess.CompletedProcess(args,0,'','')
        import subprocess
        with patch('room_reconstruction.dashboard_service.subprocess.run',side_effect=run):
            self.service.refresh('existing')
        segments=json.loads((p/'qa/capture-quality.json').read_text())['segments']
        self.assertEqual(segments[0]['thumbnail_path'],'outputs/jobs/existing/qa/capture/stages/S02_audit/r0/review/thumbnails/frame_000001.jpg')
        self.assertIsNone(segments[1]['thumbnail_path']);self.assertIsNone(segments[2]['thumbnail_path'])
        self.assertEqual(sum(a[0]=='rsync' for a in calls),1)

    def test_refresh_survives_thumbnail_fetch_failure_with_one_rsync(self):
        import subprocess
        p=self.job();job=json.loads((p/'job.json').read_text())
        job['transport']={'mode':'ssh','ssh_target':'user@host','server_root':'/remote'};atomic_json(p/'job.json',job)
        thumbs=[f'outputs/jobs/existing/stages/S02_audit/r0/review/thumbnails/frame_{i:06d}.jpg' for i in range(5)]
        live={'updated_at':'2026-01-01T00:00:00+00:00','stages':[{'stage':'S03_camera','status':'running'}],'previews':[],
              'capture_quality':{'status':'risk','segments':[{'thumbnail_path':t} for t in thumbs]}}
        calls=[]
        def run(args,**kwargs):
            calls.append(args)
            if args[0]=='ssh':return subprocess.CompletedProcess(args,0,json.dumps(live),'')
            raise subprocess.CalledProcessError(23,args)
        with patch('room_reconstruction.dashboard_service.subprocess.run',side_effect=run):
            self.service.refresh('existing')
        view=self.service.job_view('existing')
        self.assertEqual(view['stages'][0]['stage'],'S03_camera');self.assertFalse(view['telemetry']['error'])
        self.assertTrue(all(s['thumbnail_path'] is None for s in view['capture_quality']['segments']))
        self.assertEqual(sum(a[0]=='rsync' for a in calls),1)

    def test_capture_thumbnails_do_not_displace_previews_or_review_evidence(self):
        p,_=self.review_job();delivery=self.root/'end_product/existing/v001'
        for name in ('denah/plan.svg','room_tour/index.html'):
            (delivery/name).parent.mkdir(parents=True,exist_ok=True);(delivery/name).write_text('x')
        atomic_json(delivery/'manifest.json',{'artifacts':[{'file':'denah/plan.svg'},{'file':'room_tour/index.html'}]})
        state=json.loads((p/'job-status.json').read_text());state['delivery']='end_product/existing/v001';atomic_json(p/'job-status.json',state)
        thumbs=[]
        for i in range(20):
            t=p/f'qa/capture/stages/S02_audit/r0/review/thumbnails/frame_{i:06d}.jpg';t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes(b'jpg')
            thumbs.append(str(t.relative_to(self.root)))
        view=self.service.job_view('existing')
        self.assertIn('end_product/existing/v001/denah/plan.svg',view['review']['evidence'])
        self.assertIn('end_product/existing/v001/room_tour/index.html',view['review']['evidence'])
        self.assertFalse([e for e in view['review']['evidence'] if '/qa/capture/' in e])
        self.assertFalse([x for x in view['previews'] if '/qa/capture/' in x['path']])
        self.assertFalse([x for x in view['downloads'] if '/qa/capture/' in x['path']])
        self.assertEqual(self.service.artifact_file('existing',thumbs[0]).read_bytes(),b'jpg')

    def test_local_job_capture_thumbnails_are_served(self):
        p=self.job();thumb=p/'stages/S02_audit/r0/review/thumbnails/frame_000001.jpg';thumb.parent.mkdir(parents=True);thumb.write_bytes(b'jpg')
        self.saved_report(p,str(thumb.relative_to(self.root)))
        self.assertEqual(self.service.artifact_file('existing',str(thumb.relative_to(self.root))).read_bytes(),b'jpg')
        self.saved_report(p,'configs/paths.server.yaml')
        with self.assertRaises(ValueError):self.service.artifact_file('existing','configs/paths.server.yaml')

    def test_http_capture_report_download(self):
        p=self.job();self.saved_report(p,None)
        server=make_server(self.service,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5);c.request('GET','/api/jobs/existing/capture-report')
        r=c.getresponse();body=r.read();c.close()
        self.assertEqual(r.status,200);self.assertIn('text/html',r.getheader('Content-Type'))
        self.assertEqual(r.getheader('Content-Disposition'),'attachment; filename="kualitas-rekaman-existing.html"')
        self.assertIn(b'Laporan Kualitas Rekaman',body)

    def test_artifacts_allow_manifest_only_and_zip_preserves_bytes(self):
        p=self.job();delivery=self.root/'end_product/existing/v001';(delivery/'room_tour').mkdir(parents=True)
        (delivery/'room_tour/index.html').write_text('tour');(delivery/'private.txt').write_text('private')
        atomic_json(delivery/'manifest.json',{'artifacts':[{'file':'room_tour/index.html','sha256':'test','size_bytes':4}]})
        state=json.loads((p/'job-status.json').read_text());state['delivery']='end_product/existing/v001';atomic_json(p/'job-status.json',state)
        public='end_product/existing/v001/room_tour/index.html'
        self.assertEqual(self.service.artifact_file('existing',public).read_text(),'tour')
        for path in ['configs/paths.server.yaml','end_product/existing/v001/private.txt','../outside']:
            with self.assertRaises(ValueError):self.service.artifact_file('existing',path)
        import zipfile
        archive=self.service.product_zip('existing');self.addCleanup(archive.unlink,missing_ok=True)
        with zipfile.ZipFile(archive) as z:
            self.assertEqual(z.read('room_tour/index.html'),b'tour');self.assertNotIn('private.txt',z.namelist())

    def test_snapshot_failure_preserves_previous_progress_and_reports_error(self):
        import subprocess
        p=self.job();job=json.loads((p/'job.json').read_text())
        job['transport']={'mode':'ssh','ssh_target':'user@host','server_root':'/remote'};atomic_json(p/'job.json',job)
        atomic_json(p/'dashboard-snapshot.json',{'updated_at':'2026-01-01T00:00:00+00:00','stages':[{'stage':'S03_camera','status':'running'}]})
        with patch('room_reconstruction.dashboard_service.subprocess.run',side_effect=subprocess.TimeoutExpired('ssh',15)):
            self.service.refresh('existing')
        view=self.service.job_view('existing')
        self.assertEqual(view['stages'][0]['stage'],'S03_camera')
        self.assertIn('belum dapat diambil',view['telemetry']['error'])

    def test_completed_job_cannot_start_duplicate_controller(self):
        p=self.job()
        with self.assertRaises(ValueError):self.service.resume_job('existing')
        self.assertFalse(self.service.control()['busy'])
        atomic_json(p/'controller-progress.json',dict(phase='awaiting_review',started_at='2026-10-16T01:00:00Z',updated_at='2026-10-16T01:00:10Z'))
        view=self.service.job_view('existing')
        self.assertEqual(view['elapsed_seconds'],10)
        self.assertEqual(view['elapsed_basis'],'controller')

    def test_http_token_origin_host_and_video_range(self):
        server=make_server(self.service,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        host=f'127.0.0.1:{server.server_port}'
        def request(method,path,body=None,headers=None):
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            c.request(method,path,body=body,headers=headers or {});r=c.getresponse();data=r.read();status=r.status;h=dict(r.getheaders());c.close();return status,data,h
        status,body,_=request('GET','/api/config');self.assertEqual(status,200);token=json.loads(body)['token']
        self.assertEqual(request('POST','/api/jobs','{}',{'Content-Type':'application/json'})[0],403)
        self.assertEqual(request('GET','/api/config',headers={'Host':'attacker.invalid'})[0],403)
        headers={'X-ArchiCon-Token':token,'Origin':'https://attacker.invalid','Content-Type':'application/json'}
        self.assertEqual(request('POST','/api/jobs','{}',headers)[0],403)
        headers.update(Origin='http://'+host)
        self.assertEqual(request('POST','/api/jobs',json.dumps({'input_path':'raw_videos/source.MOV','job_id':'bad/id'}),headers)[0],400)
        with patch.object(self.service,'start_job',return_value={'job_id':'workshop_001'}) as start:
            status,body,_=request('POST','/api/jobs',json.dumps({'input_path':'raw_videos/source.MOV','job_id':'workshop_001',
                'scope':{'kind':'single_room','name':'Workshop'}}),headers)
            self.assertEqual(status,201)
            self.assertEqual(start.call_args.args[2]['kind'],'single_room')
        status,body,h=request('GET','/api/video?path=raw_videos/source.MOV',headers={'Range':'bytes=1-4'})
        self.assertEqual(status,206);self.assertEqual(body,b'ideo');self.assertEqual(h['Content-Range'],'bytes 1-4/11')
        self.assertEqual(request('GET','/api/video?path=../configs/paths.server.yaml')[0],400)
        headers.update({'Content-Type':'application/octet-stream'})
        status,body,_=request('POST','/api/uploads?filename=phone.MOV',b'upload bytes',headers)
        self.assertEqual(status,201)
        uploaded=json.loads(body)['path']
        self.assertEqual(request('GET','/api/video?path='+uploaded)[1],b'upload bytes')

    def test_http_lan_mode_allows_only_lan_and_loopback_hosts(self):
        server=make_server(self.service,port=0,lan_hosts=['192.0.2.10'])
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        self.assertEqual(server.server_address[0],'0.0.0.0')
        def request(host,path='/api/config'):
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            c.request('GET',path,headers={'Host':host});r=c.getresponse();r.read();c.close();return r.status
        self.assertEqual(request(f'192.0.2.10:{server.server_port}'),200)
        self.assertEqual(request(f'127.0.0.1:{server.server_port}'),200)
        self.assertEqual(request('attacker.invalid'),403)
        self.assertEqual(request(f'192.0.2.11:{server.server_port}'),403)

    def test_http_default_binds_loopback(self):
        server=make_server(self.service,port=0);self.addCleanup(server.server_close)
        self.assertEqual(server.server_address[0],'127.0.0.1')

    def loop_job(self, jid='existing'):
        directory=self.job(jid)
        state=json.loads((directory/'job-status.json').read_text());state['execution_status']='awaiting_loop_check'
        atomic_json(directory/'job-status.json',state)
        base=directory/'qa/loop-check';(base/'thumbs').mkdir(parents=True)
        for fid in ('f0','f9'):(base/'thumbs'/(fid+'.jpg')).write_bytes(b'jpg')
        pairs=[dict(a=dict(frame_id='f0',t=1.0,image='thumbs/f0.jpg'),b=dict(frame_id='f9',t=31.0,image='thumbs/f9.jpg'),
                    shared=40,bucket_shared=40,angle_degrees=12.0,distance_steps=2.5)]
        coverage=dict(baseline=dict(frames=150,areas=3),continuity=dict(frames=158,areas=1),lost=[dict(start=47.1,end=47.8)])
        atomic_json(base/'loop-pairs.json',dict(schema_version=1,pairs=pairs,coverage=coverage))
        atomic_json(base/'loop-check.json',dict(status='awaiting',pairs_run='pairs_A001',loop_pairs_sha256='x'))
        return directory

    def test_job_view_exposes_loop_check_pairs(self):
        self.loop_job()
        view=self.service.job_view('existing')
        self.assertEqual(view['execution_status'],'awaiting_loop_check')
        check=view['loop_check']
        self.assertEqual((check['status'],check['decision']),('awaiting',None))
        self.assertEqual(check['coverage']['continuity']['areas'],1)
        pair=check['pairs'][0]
        self.assertEqual(pair['a'],dict(t=1.0,image='outputs/jobs/existing/qa/loop-check/thumbs/f0.jpg'))
        self.assertEqual((pair['shared'],pair['angle_degrees'],pair['distance_steps']),(40,12.0,2.5))
        self.assertEqual(self.service.artifact_file('existing',pair['b']['image']).name,'f9.jpg')

    def test_stale_loop_decision_shows_new_check(self):
        directory=self.loop_job()
        atomic_json(directory/'loop-check-decision.json',dict(decision='approved',pairs_run='pairs_A000',loop_pairs_sha256='old'))
        check=self.service.job_view('existing')['loop_check']
        self.assertEqual((check['status'],check['decision']),('awaiting',None))

    def test_job_view_without_loop_check_is_none(self):
        self.job();self.assertIsNone(self.service.job_view('existing')['loop_check'])

    def test_loop_thumbnails_are_not_previews(self):
        self.loop_job();view=self.service.job_view('existing')
        self.assertFalse(any('loop-check' in p['path'] for p in view['previews']))
        self.assertFalse(any('loop-check' in d['path'] for d in view['downloads']))

    def test_decide_loop_check_records_then_resumes(self):
        self.loop_job()
        with patch('room_reconstruction.pipeline_continuity.record_loop_decision',return_value={'decision':'rejected'}) as record, \
                patch.object(self.service,'resume_job',return_value={'job_id':'existing','pid':1}) as resume:
            result=self.service.decide_loop_check('existing','rejected')
        self.assertEqual(record.call_args.args[2],'rejected');resume.assert_called_once_with('existing')
        self.assertEqual(result,dict(decision='rejected',resumed={'job_id':'existing','pid':1}))

    def test_reaper_keeps_awaiting_loop_check(self):
        directory=self.loop_job()
        self.controller.write_text('import sys\nsys.exit(76)\n')
        self.service.resume_job('existing')
        for _ in range(50):
            if not self.service.control()['busy']:break
            time.sleep(.05)
        time.sleep(.2)
        self.assertEqual(json.loads((directory/'job-status.json').read_text())['execution_status'],'awaiting_loop_check')

    def test_http_loop_check_requires_token_and_valid_decision(self):
        self.loop_job();server=make_server(self.service,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        host=f'127.0.0.1:{server.server_port}'
        def request(body,headers=None):
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            c.request('POST','/api/jobs/existing/loop-check',body=json.dumps(body),headers=headers or {'Content-Type':'application/json'});r=c.getresponse();data=r.read();c.close();return r.status,data
        self.assertEqual(request({'decision':'approved'})[0],403)
        c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5);c.request('GET','/api/config');token=json.loads(c.getresponse().read())['token'];c.close()
        headers={'Content-Type':'application/json','X-ArchiCon-Token':token,'Origin':'http://'+host}
        self.assertEqual(request({'decision':'maybe'},headers)[0],400)
        with patch.object(self.service,'decide_loop_check',return_value={'decision':'approved','resumed':{}}) as decide:
            status,body=request({'decision':'approved'},headers)
        self.assertEqual(status,200);decide.assert_called_once_with('existing','approved')

    def test_job_view_exposes_latest_compaction(self):
        directory=self.job()
        self.assertIsNone(self.service.job_view('existing')['compaction'])
        for number,total,when in ((1,10,'2026-12-01T01:00:00+00:00'),(2,25,'2026-12-01T02:00:00+00:00')):
            atomic_json(directory/f'compaction/compaction-{number:03d}.json',dict(removed=[],linked=[],bytes=dict(total=total),created_at=when))
        self.assertEqual(self.service.job_view('existing')['compaction'],dict(bytes_freed=25,created_at='2026-12-01T02:00:00+00:00'))

    def test_compact_reports_running_server_worker_as_busy(self):
        import subprocess
        self.job()
        failure=subprocess.CalledProcessError(1,['ssh'],stderr='RuntimeError: Already running: worker.lock')
        with patch('room_reconstruction.pipeline_cli.compact_job',side_effect=failure):
            with self.assertRaises(BusyError):self.service.compact('existing',False)

    def test_http_compact_requires_token_and_calls_service(self):
        self.job();server=make_server(self.service,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        host=f'127.0.0.1:{server.server_port}'
        def request(body,headers=None):
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            c.request('POST','/api/jobs/existing/compact',body=json.dumps(body),headers=headers or {'Content-Type':'application/json'});r=c.getresponse();data=r.read();c.close();return r.status,data
        self.assertEqual(request({'dry_run':True})[0],403)
        c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5);c.request('GET','/api/config');token=json.loads(c.getresponse().read())['token'];c.close()
        headers={'Content-Type':'application/json','X-ArchiCon-Token':token,'Origin':'http://'+host}
        with patch.object(self.service,'compact',return_value={'bytes':{'total':0}}) as compact:
            status,body=request({'dry_run':True},headers)
        self.assertEqual(status,200);compact.assert_called_once_with('existing',True)

    def test_http_manual_review_endpoint_requires_token_and_reject_reason(self):
        self.review_job();server=make_server(self.service,port=0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        self.addCleanup(server.server_close);self.addCleanup(server.shutdown)
        host=f'127.0.0.1:{server.server_port}'
        def request(body,headers=None):
            c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5)
            c.request('POST','/api/jobs/existing/review',body=json.dumps(body),headers=headers or {'Content-Type':'application/json'});r=c.getresponse();data=r.read();status=r.status;c.close();return status,data
        status,_=request({'decision':'reject','reason':'x'});self.assertEqual(status,403)
        c=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=5);c.request('GET','/api/config');response=c.getresponse();token=json.loads(response.read())['token'];c.close()
        headers={'Content-Type':'application/json','X-ArchiCon-Token':token,'Origin':'http://'+host}
        self.assertEqual(request({'decision':'reject','reason':' '},headers)[0],400)
        with patch.object(self.service,'apply_dashboard_review',return_value={'decision':'needs_capture'}):
            status,body=request({'decision':'reject','reason':'holes'},headers)
        self.assertEqual(status,200);self.assertEqual(json.loads(body)['decision'],'needs_capture')


if __name__=='__main__':unittest.main()
