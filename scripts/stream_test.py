import torch
import time

tmp_1 = torch.randn(10, 2048).cuda()
tmp_2 = torch.randn(10, 2048).cuda()

streams = [torch.cuda.Stream() for _ in range(3)]

tmp_list = []

# Perform slicing in different streams
# torch.cuda.synchronize()  # Make sure all previous operations are done

start_time = time.time()
tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))
end_time = time.time()

with torch.cuda.stream(streams[0]):
    # start_time = time.time()
    tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))
    # end_time = time.time()

with torch.cuda.stream(streams[1]):
    tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))
    
with torch.cuda.stream(streams[2]):
    tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))

# Synchronize streams
# torch.cuda.synchronize()


print(f'Multiple stream time: {end_time - start_time}')
print(len(tmp_list))

new_tmp_list = []
start_time = time.time()
new_tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))
new_tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))
new_tmp_list.append(torch.cat([tmp_1, tmp_2], dim=0))
end_time = time.time()
print(f'Sequential time: {end_time - start_time}')
print(len(new_tmp_list))


