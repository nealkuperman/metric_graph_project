nvcc = nvcc

targets = test_lu_factorization

all: $(targets)

%: %.cu
	$(nvcc) $< -o $@

clean:
	rm -f $(targets)
