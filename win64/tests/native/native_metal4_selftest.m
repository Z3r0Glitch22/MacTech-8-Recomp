#include <stdio.h>
#include "../../runtime/native/MT8NativeMetal4.h"

int main(void) {
    int rc = mt8_native_selftest_run();
    printf("MT8 native Metal 4 focused regression: %s (rc=%d)\n", rc == 0 ? "PASS" : "FAIL", rc);
    return rc == 0 ? 0 : 1;
}
