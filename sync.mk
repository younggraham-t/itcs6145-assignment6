REMOTE = gyoung22@hpc-student.uncc.edu:~/assignment6

push:
	rsync -avz --info=progress2 --exclude='.git/' --exclude='vis_tools/' --exclude='results/' ./ $(REMOTE)/

pull:
	rsync -avzu --info=progress2  $(REMOTE)/results/ ./results/
	

