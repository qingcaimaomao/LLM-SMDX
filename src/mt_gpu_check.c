#include <stdio.h>

int main(void){
    printf("=== llm-smdx-gpu: GPU backend check ===\n\n");
    printf("backend : CPU-only (build.sh was run without -gpu)\n");
    printf("gpu lib : not built\n");
    printf("\nRESULT: no GPU backend -> keep CPU (-gpu 0)\n");
    return 1;
}
