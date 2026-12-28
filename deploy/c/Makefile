CC ?= gcc
CFLAGS ?= -O2 -Wall -Wextra
test_loadstore: nafnet_raw_io.c test_loadstore.c nafnet_raw_io.h
	$(CC) $(CFLAGS) -o $@ nafnet_raw_io.c test_loadstore.c -lm
clean:
	rm -f test_loadstore
