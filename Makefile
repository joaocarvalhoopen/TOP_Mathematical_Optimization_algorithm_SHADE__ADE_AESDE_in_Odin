all:
	odin build . -out:shade_optimizer_odin.exe -o:speed --no-bounds-check --microarch:native

all_c:
	gcc shade_optimizer_08_parallel_o_melhor_paralelo.c -o shade_optimizer.exe -lm -O3

clean:
	rm -f shade_optimizer.exe shade_optimizer_odin.exe

run_odin:
	./shade_optimizer_odin.exe
	
run:
	./shade_optimizer.exe
