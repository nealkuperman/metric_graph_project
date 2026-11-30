CC      = cc
CFLAGS  = -std=c11 -Wall -Wextra
LDLIBS  = -lm
SRC     = ../src
MODEL   = ../models
INCLUDE = ../include
TARGET  = compare_rk4_backward_euler
OUTPUT  = rk4_vs_backward_euler.csv

all: $(TARGET)

$(TARGET): compare_rk4_backward_euler.c $(SRC)/rk4.c $(INCLUDE)/rk4.h $(SRC)/backward_euler.c $(INCLUDE)/backward_euler.h $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h $(SRC)/lu_factorization.c $(INCLUDE)/lu_factorization.h $(SRC)/lu_solve.c $(INCLUDE)/lu_solve.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -I$(MODEL) -I$(SRC) -o $@ compare_rk4_backward_euler.c $(SRC)/rk4.c $(SRC)/backward_euler.c $(SRC)/metric_graph.c $(MODEL)/reaction_diffusion_fd.c $(SRC)/lu_factorization.c $(SRC)/lu_solve.c $(LDLIBS)

run: $(TARGET)
	./$(TARGET) $(OUTPUT)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
