// Optimize the summed first-harmonic response, with repeated phases counted exactly.
#include <vector>
#include <complex>
#include <cmath>
#include <numeric>
#include <random>
#include <algorithm>
using Z = std::complex<double>;
struct Link {
    int a, b;
    double s, t;
    Z c;
};
static inline Z get(const Z &z, double s) { return {z.real(), s * z.imag()}; }
static inline double eval(Z a, Z b, Z u) {
    return a.real() * u.real() - a.imag() * u.imag() +
           b.real() * (u.real() * u.real() - u.imag() * u.imag()) -
           2 * b.imag() * u.real() * u.imag();
}
extern "C" double optimize(int n, int ne, const int *h, const int *s, const Z *c,
                           const unsigned char *centric, const double *base, double *phi, int nt,
                           const double *temp, unsigned long long seed, double *trace,
                           double *spectrum, int hold) {
    std::vector<Z> z(n + 1, Z(1, 0));
    std::vector<std::vector<Link>> first(n), second(n);
    std::vector<Z> third(n);
    std::vector<int> order;
    for (int i = 0; i < n; i++)
        z[i] = std::polar(1., phi[i]);
    // Each phase has up to three signed appearances. Combine repeats before making
    // the adjacency list. Index n is a dummy unit phasor, never an unknown.
    for (int l = 0; l < ne; l++) {
        const int *u = h + 3 * l, *p = s + 3 * l;
        for (int j = 0; j < 3; j++) {
            if ((j && u[j] == u[0]) || (j == 2 && u[j] == u[1]))
                continue;
            int k = u[j], m = 0, others[2] = {n, n}, eps[2] = {1, 1}, nto = 0;
            for (int r = 0; r < 3; r++)
                if (u[r] == k)
                    m += p[r];
                else {
                    others[nto] = u[r];
                    eps[nto++] = p[r];
                }
            if (!m)
                continue;
            // Symmetry can reduce h, g-h and -g to a single variable.
            if (std::abs(m) == 3) {
                third[k] += m > 0 ? c[l] : std::conj(c[l]);
                continue;
            }
            int d = (m > 0) ? 1 : -1;
            Link link{others[0], others[1], double(d * eps[0]), double(d * eps[1]),
                      d > 0 ? c[l] : std::conj(c[l])};
            if (abs(m) == 1)
                first[k].push_back(link);
            else
                second[k].push_back(link);
        }
    }
    for (int i = 0; i < n; i++)
        if (centric[i] < 2 && (!first[i].empty() || !second[i].empty() || third[i] != Z{}))
            order.push_back(i);
    auto field = [&](const std::vector<Link> &links) {
        Z a(0., 0.);
        for (auto &v : links)
            a += v.c * get(z[v.a], v.s) * get(z[v.b], v.t);
        return a;
    };
    auto score = [&]() {
        double e = 0.;
        for (int l = 0; l < ne; l++) {
            Z u = c[l];
            for (int j = 3 * l; j < 3 * l + 3; j++)
                u *= get(z[h[j]], s[j]);
            e += u.real();
        }
        return e;
    };
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> uni(0., 1.);
    const double pi = acos(-1.);
    double energy = score();
    trace[0] = energy;
    for (int t = 0; t < nt; t++) {
        std::shuffle(order.begin(), order.end(), rng);
        for (const int j : order) {
            Z a = field(first[j]), b = field(second[j]), d = third[j];
            auto local = [&](Z u) {
                double e = eval(a, b, u);
                return d == Z{} ? e : e + real(d * u * u * u);
            };
            if (spectrum) {
                spectrum[6 * j] = a.real();
                spectrum[6 * j + 1] = a.imag();
                spectrum[6 * j + 2] = b.real();
                spectrum[6 * j + 3] = b.imag();
                spectrum[6 * j + 4] = d.real();
                spectrum[6 * j + 5] = d.imag();
            }
            // Local score: Re(a exp(i phi) + b exp(2i phi) + d exp(3i phi)).
            double val[24], ang[24];
            int k = 0;
            if (centric[j]) {
                ang[k++] = base[j];
                ang[k++] = base[j] + pi;
            } else {
                ang[k++] = phi[j];
                double step = (.0277777778 + uni(rng) / 12.) * pi;
                ang[k++] = phi[j] - step;
                ang[k++] = phi[j] + step;
                double off = uni(rng) * pi / 4.;
                for (int r = 0; r < 8; r++)
                    ang[k++] = off + r * pi / 4.;
                // Cold polish: add the first-harmonic optimum and Newton proposals.
                if (temp[t] <= 0) {
                    double q = -std::arg(a);
                    ang[k++] = q;
                    if (d != Z{})
                        for (int r = 0; r < 3; r++)
                            ang[k++] = (2 * pi * r - std::arg(d)) / 3;
                    for (int m = 0; m < 4; m++) {
                        Z u = std::polar(1., q);
                        double g = -imag(a * u + 2. * b * u * u), H = real(a * u + 4. * b * u * u);
                        if (d != Z{}) {
                            Z w = d * u * u * u;
                            g -= 3 * imag(w);
                            H += 9 * real(w);
                        }
                        if (H <= 1e-15)
                            break;
                        q += std::clamp(g / H, -.6, .6);
                        ang[k++] = q;
                    }
                }
            }
            int im = 0;
            for (int m = 0; m < k; m++) {
                val[m] = local(std::polar(1., ang[m]));
                if (val[m] > val[im])
                    im = m;
            }
            // At positive temperature sample from the discrete Boltzmann weights.
            if (temp[t] > 0) {
                double max = val[im], tot = 0.;
                for (int m = 0; m < k; m++)
                    tot += (val[m] = std::exp((val[m] - max) / temp[t]));
                double r = uni(rng) * tot;
                for (int m = 0; m < k; m++) {
                    r -= val[m];
                    if (r <= 0.) {
                        im = m;
                        break;
                    }
                }
            }
            if (!hold) {
                Z next = std::polar(1., ang[im]);
                energy += local(next) - local(z[j]);
                z[j] = next;
                phi[j] = ang[im];
            }
        }
        trace[t + 1] = energy;
    }
    return score();
}
