#!/usr/bin/env python3

import subprocess
import time
import signal
import sys

class MasterController:
    def __init__(self):
        self.slave_processes = []
        self.drone_configs = [
            {"drone_id": 1, "target_tag": 0, "namespace": "iris_1"},
            {"drone_id": 2, "target_tag": 1, "namespace": "iris_2"},
            {"drone_id": 3, "target_tag": 2, "namespace": "iris_3"},
        ]
    
    def start_slave(self, drone_id, target_tag, namespace):
        """Tek bir slave script başlat"""
        print(f"[MASTER] Starting Slave for Drone {drone_id} -> Tag {target_tag}")
        
        cmd = [
            "python3",
            "/home/sevval/Desktop/Apriltag Landing/slave_apriltag_uxrce.py",
            "--drone-id", str(drone_id),
            "--target-tag", str(target_tag),
            "--namespace", namespace
        ]
        
        process = subprocess.Popen(cmd)
        self.slave_processes.append({
            "process": process,
            "drone_id": drone_id,
            "target_tag": target_tag,
            "namespace": namespace
        })
        
        return process
    
    def start_all_slaves(self):
        """Tüm slave'leri başlat"""
        print("[MASTER] Starting all slave scripts...")
        
        for config in self.drone_configs:
            self.start_slave(
                config["drone_id"],
                config["target_tag"],
                config["namespace"]
            )
            time.sleep(2)  # Slave'ler arasında 2 saniye bekle
        
        print(f"[MASTER] All {len(self.slave_processes)} slaves started")
    
    def monitor_slaves(self):
        """Slave'lerin durumunu izle"""
        print("[MASTER] Monitoring slaves... Press Ctrl+C to stop all")
        
        try:
            while True:
                for slave in self.slave_processes:
                    poll = slave["process"].poll()
                    if poll is not None:
                        print(f"[MASTER] Slave {slave['drone_id']} terminated with code {poll}")
                
                # Tüm slave'ler bittiyse master'ı kapat
                if all(s["process"].poll() is not None for s in self.slave_processes):
                    print("[MASTER] All slaves finished. Shutting down.")
                    break
                
                time.sleep(1)
        
        except KeyboardInterrupt:
            print("\n[MASTER] Shutdown requested. Stopping all slaves...")
            self.stop_all_slaves()
    
    def stop_all_slaves(self):
        """Tüm slave'leri durdur"""
        for slave in self.slave_processes:
            if slave["process"].poll() is None:
                print(f"[MASTER] Stopping Slave {slave['drone_id']}")
                slave["process"].send_signal(signal.SIGINT)
                slave["process"].wait(timeout=5)
        
        print("[MASTER] All slaves stopped")
    
    def run(self):
        """Master scripti çalıştır"""
        print("=" * 60)
        print("MASTER APRILTAG LANDING CONTROLLER")
        print("=" * 60)
        print(f"Managing {len(self.drone_configs)} drones")
        
        for config in self.drone_configs:
            print(f"  - Drone {config['drone_id']} ({config['namespace']}) -> Tag {config['target_tag']}")
        
        print("=" * 60)
        
        self.start_all_slaves()
        self.monitor_slaves()

def main():
    master = MasterController()
    
    def signal_handler(sig, frame):
        print("\n[MASTER] Signal received, shutting down...")
        master.stop_all_slaves()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        master.run()
    except Exception as e:
        print(f"[MASTER] Error: {e}")
        master.stop_all_slaves()

if __name__ == "__main__":
    main()