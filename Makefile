CC     = gcc
MPICC  = mpicc
CFLAGS = -O2 -Wall
LIBS   = -lm

all: serial_main par_main

serial_main: serial_main.c
	$(CC) $(CFLAGS) -o serial_main serial_main.c $(LIBS)

par_main: par_main.c
	$(MPICC) $(CFLAGS) -o par_main par_main.c $(LIBS)

clean:
	rm -f serial_main par_main results.txt

.PHONY: all clean
