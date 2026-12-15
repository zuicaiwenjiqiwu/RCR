#include "public_repo/SuperposedBBH.c"
#ifdef _WIN32
__declspec(dllexport)
#endif
void evaluate(const double *event, double metric[][4], const double *state) {
    SuperposedBBH(event, metric, state);
}
