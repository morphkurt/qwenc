CC      = cc
CFLAGS  = -O3 -march=native -std=c11 -Wall -Wextra
LDFLAGS = -lm

qwen: qwen.c
	$(CC) $(CFLAGS) -o qwen qwen.c $(LDFLAGS)

clean:
	rm -f qwen

.PHONY: clean
