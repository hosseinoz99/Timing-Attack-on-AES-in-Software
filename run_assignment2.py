import subprocess, sys
subprocess.run([sys.executable, "/mnt/data/solve_assignment2.py", "--csv", "/mnt/data/Timing_Noisy.csv", "--outdir", "/mnt/data/Assignment2_Out", "--lastname", "Bakshi"], check=True)
