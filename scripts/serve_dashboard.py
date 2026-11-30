#!/usr/bin/env python3
"""Start ArchiCon's local input/progress/output dashboard."""
import argparse
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--lan',action='store_true',help='Also serve on this machine\'s LAN address, without login')
    args=parser.parse_args()
    lan_hosts=()
    if args.lan:
        import socket
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:
            probe.connect(('192.0.2.1',9))  # UDP connect sends nothing; it picks the outgoing interface.
            lan_hosts=(probe.getsockname()[0],)
    from room_reconstruction.dashboard_service import DashboardService
    from room_reconstruction.dashboard_http import make_server
    service=DashboardService(ROOT);server=make_server(service,port=args.port,lan_hosts=lan_hosts)
    service.start_monitor()
    for host in ('127.0.0.1',*lan_hosts):
        print(f'ArchiCon → http://{host}:{server.server_port}',flush=True)
    if lan_hosts:print('PERINGATAN mode LAN: tanpa login. Semua device di jaringan ini bisa melihat interior dan menjalankan job. Pakai hanya di jaringan tepercaya.',flush=True)
    print('Review manual · output end_product/<job_id>/vNNN · Ctrl+C menutup web, bukan worker.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:service.stop_monitor();server.server_close()


if __name__=='__main__':main()
