// Direct 3-beam harmonic, contracted with the original binned thickness distribution.
// Eigenvalues depend on cos(theta); the two imaginary cases share roots.
#include <cmath>
#include <algorithm>
#include <complex>
using C = std::complex<double>;
constexpr int nfft = 32768;
constexpr double pi = 3.14159265358979323846;
static inline C kernel(double gap, const C *f) {
    double x = gap * 100., y = x * nfft;
    int b = (int)std::floor(y);
    double d = y - b;
    // cubic interpolation in the periodic characteristic function only.
    auto val = [&](int i) { return f[(b + i) & (nfft - 1)]; };
    C z = val(-1) * (-d * (d - 1) * (d - 2) / 6.) + val(0) * ((d + 1) * (d - 1) * (d - 2) * .5) +
          val(1) * (-(d + 1) * d * (d - 2) * .5) + val(2) * ((d + 1) * d * (d - 1) / 6.);
    return z * ((std::abs(x) < 1e-10) ? 1. : std::sin(pi * x) / (pi * x));
}
static inline double term(double e0, double e1, double e2, double a, double b, double c, int cs,
                          const C *f) {
    double m = (e0 + e1 + e2) / 3., t = e0 - m, u = e1 - m, v = e2 - m;
    double p = std::sqrt((t * t + u * u + v * v + 2. * (a * a + b * b + c * c)) / 6.);
    double det = t * u * v + 2 * a * b * c * cs - t * c * c - u * b * b - v * a * a;
    double gamma = std::acos(std::clamp(det / (2 * p * p * p), -1., 1.)) / 3.;
    double lo = 2 * p * std::cos(gamma + 2 * pi / 3), hi = 2 * p * std::cos(gamma);
    double eig[3] = {lo, -lo - hi, hi};
    double re[3], im[3], out = 0.;
    for (int i = 0; i < 3; i++) {
        double den = (eig[i] - eig[(i + 1) % 3]) * (eig[i] - eig[(i + 2) % 3]);
        if (std::abs(den) < 1.e-26)
            return NAN;
        re[i] = (a * (eig[i] - v) + cs * b * c) / den;
        im[i] = b * c / den;
        if (cs)
            out += re[i] * re[i];
    }
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++) {
            C k = kernel(eig[i] - eig[j], f);
            if (cs)
                out += 2. * re[i] * re[j] * k.real();
            else
                out -= 2. * (im[i] * re[j] - re[i] * im[j]) * k.imag();
        }
    return out;
}
extern "C" void eval3(int n, int t, int j, double a, const double *b, const double *c,
                      const double *ex, const double *w, const C *f, C *out) {
    for (int i = 0; i < n; i++) {
        const double *e = ex + i * (j + 2);
        for (int g = 0; g < j; g++) {
            double real = (term(e[0], e[1], e[g + 2], a, b[g], c[g], 1, f) -
                           term(e[0], e[1], e[g + 2], a, b[g], c[g], -1, f)) *
                          .5;
            double imag = -term(e[0], e[1], e[g + 2], a, b[g], c[g], 0, f);
            for (int q = 0; q < t; q++)
                out[q * j + g] += w[q * n + i] * C(real, imag);
        }
    }
}
