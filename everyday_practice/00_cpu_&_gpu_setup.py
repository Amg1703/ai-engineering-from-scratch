import torch 
import time 
"""
WE ARE FIRST CALCULATING THE TIME TAKEN BY THE CPU TO PERFORM THE MATRIX MULTIPLICATION
"""
#WE ARE CREATING A RANDOM MATRIX OF 5000 X 5000
size=5000
a_cpu_matrix = torch.randn(size,size)
b_cpu_matrix = torch.randn(size,size)

# THE @ OPERATOR IS USED TO PERFORM MATRIX MULTIPLICATION BETWEEN THE 2 MATRICES 
# @ CALLS TO matrix_mult()
start_time = time.time()
c_cpu_matrix = a_cpu_matrix@b_cpu_matrix
time_taken_by_cpu=time.time() - start_time
print(f"CPU: {time_taken_by_cpu:.3f}s")


"""
NOW WE ARE CALCULATING THE TIME TAKEN BY THE GPU TO PERFORM THE MATRIX MULTIPLICATION AND COMPARING IT WITH THE CPU 
"""
# RETURNS TRUE ONLY IF A GPU IS AVAILABLE WITH CUDA ON IT
if torch.cuda.is_available():
  a_gpu_matrix=a_cpu_matrix.to("cuda")
  b_gpu_matrix=b_cpu_matrix.to("cuda")
  # GPU OPERATIONS ARE ASYNCHRONOUS SO IF ASKED FOR TIMING IT JUST RETURNS THE ID OF OPERATIONS
  # BEFORE THEY ARE ACUTALLY COMPLETED
  # THE SYNCHRONIZE FUNCTION IS USED TO WAIT FOR ALL KERNELS TO COMPLETE THEIR QUEUED ACTION FULLY
  # SO WE ARE MAKING SURE ALL THE DATA IS LOADED INTO THE KERNELS AND EVERY OTHER PENDING ACTION IS COMPLETE
  # BEFORE STARTING THE TIMER TO GET THE PRECISE TIMING
  torch.cuda.synchronize()
  gpu_start_time = time.time()
  c_gpu_matrix = a_gpu_matrix@b_gpu_matrix
  # WE ARE SYNCHRONIZING AGAIN BECAUSE ELSE IT WILL JUST QUEUE THE OPERATIONS ON THE KERNELS
  # AND JUST RETURN THE QUEING TIME BEFORE ACTUALLY PERFORMING ALL THE MATRIX MULTIPLICATION
  torch.cuda.synchronize()
  time_taken_by_gpu=gpu_start_time-time.time()
  print(f"GPU: {time_taken_by_gpu:.3f}s")
  print(f"Speedup: {time_taken_by_cpu / time_taken_by_gpu:.0f}x")
