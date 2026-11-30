CC      = cc
CFLAGS  = -std=c11 -Wall -Wextra
LDLIBS  = -lm
SRC     = ../src
MODEL   = ../models
INCLUDE = ../include

TESTS   = test_lu_factorization test_lu_solve test_reaction_diffusion_fd test_backward_euler test_manufactured_solution test_rk4

all: $(TESTS)

test_lu_factorization: test_lu_factorization.c $(SRC)/lu_factorization.c $(INCLUDE)/lu_factorization.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -o $@ test_lu_factorization.c $(SRC)/lu_factorization.c $(LDLIBS)

test_lu_solve: test_lu_solve.c $(SRC)/lu_factorization.c $(SRC)/lu_solve.c $(INCLUDE)/lu_factorization.h $(INCLUDE)/lu_solve.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -o $@ test_lu_solve.c $(SRC)/lu_factorization.c $(SRC)/lu_solve.c $(LDLIBS)

test_reaction_diffusion_fd: test_reaction_diffusion_fd.c $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h
	$(CC) $(CFLAGS) -o $@ test_reaction_diffusion_fd.c $(SRC)/metric_graph.c $(MODEL)/reaction_diffusion_fd.c $(LDLIBS)

test_backward_euler: test_backward_euler.c $(SRC)/backward_euler.c $(INCLUDE)/backward_euler.h $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h $(SRC)/lu_factorization.c $(INCLUDE)/lu_factorization.h $(SRC)/lu_solve.c $(INCLUDE)/lu_solve.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -o $@ test_backward_euler.c $(SRC)/backward_euler.c $(SRC)/metric_graph.c $(MODEL)/reaction_diffusion_fd.c $(SRC)/lu_factorization.c $(SRC)/lu_solve.c $(LDLIBS)

test_manufactured_solution: test_manufactured_solution.c $(SRC)/backward_euler.c $(INCLUDE)/backward_euler.h $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h $(SRC)/lu_factorization.c $(INCLUDE)/lu_factorization.h $(SRC)/lu_solve.c $(INCLUDE)/lu_solve.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -I$(MODEL) -I$(SRC) -o $@ test_manufactured_solution.c $(SRC)/backward_euler.c $(SRC)/metric_graph.c $(MODEL)/reaction_diffusion_fd.c $(SRC)/lu_factorization.c $(SRC)/lu_solve.c $(LDLIBS)

test_rk4: test_rk4.c $(SRC)/rk4.c $(INCLUDE)/rk4.h $(SRC)/metric_graph.c $(INCLUDE)/metric_graph.h $(MODEL)/reaction_diffusion_fd.c $(MODEL)/reaction_diffusion_fd.h
	$(CC) $(CFLAGS) -I$(INCLUDE) -I$(MODEL) -o $@ test_rk4.c $(SRC)/rk4.c $(SRC)/metric_graph.c $(MODEL)/reaction_diffusion_fd.c $(LDLIBS)

test: all
	@for t in $(TESTS); do \
		echo "=== $$t ==="; \
		./$$t || exit 1; \
	done

clean:
	rm -f $(TESTS) test_lu
	rm -rf *.dSYM

.PHONY: all test clean
