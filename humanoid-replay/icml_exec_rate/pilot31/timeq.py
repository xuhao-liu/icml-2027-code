import os,subprocess;print(subprocess.run(['sh','timeall.sh',os.environ['CUDA_VISIBLE_DEVICES']],capture_output=True,text=True))
