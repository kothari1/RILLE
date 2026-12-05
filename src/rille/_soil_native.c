/* Native (C) transcription of rille.soil.SoilModel.apply/step for the CPU hot path.
 *
 * Called through ctypes (which releases the GIL), so threaded Batch workers run
 * soil and mj_step concurrently. Every expression mirrors the Python reference in
 * src/rille/soil.py term by term and in the same evaluation order, and links the
 * same C runtime's exp/pow/sqrt, so results are bit-identical to the scalar path
 * (tests/test_soil_native.py checks it). Build with floating-point contraction
 * off (no FMA): see rille/soil_native.py.
 */
#include <float.h>
#include <math.h>
#include <string.h>

#include <mujoco/mujoco.h>

#if defined(_WIN32)
#define RILLE_EXPORT __declspec(dllexport)
#else
#define RILLE_EXPORT __attribute__((visibility("default")))
#endif

#define RILLE_SOIL_ABI 1
#define RILLE_MAX_WHEELS 16
#define RILLE_DETAIL 13

typedef void (*rille_step_fn)(const mjModel*, mjData*);

typedef struct {
  /* force law (_ScalarSoil) */
  double modulus, sink_scale, sink_power, sink_cap, n1, radius, width;
  double cohesion, tan_phi, k_x, k_y, length, floor_v;
  /* SoilModel */
  double max_load_n;
  int terrain, nwheel, ngeom;
  int body[RILLE_MAX_WHEELS];
  int root[RILLE_MAX_WHEELS];
  const int* row_of_geom; /* ngeom entries, -1 = not a wheel */
  rille_step_fn mj_step;
} rille_soil_params;

RILLE_EXPORT int rille_soil_abi(void) { return RILLE_SOIL_ABI; }
RILLE_EXPORT int rille_soil_mujoco_header(void) { return mjVERSION_HEADER; }
RILLE_EXPORT int rille_soil_params_size(void) { return (int)sizeof(rille_soil_params); }

/* Python's min(a, b) / max(a, b): keep the first unless the second is strictly better. */
static double py_min(double a, double b) { return b < a ? b : a; }
static double py_max(double a, double b) { return b > a ? b : a; }

/* CPython 3.11-3.13 math.hypot for two finite arguments (vector_norm in
 * Modules/mathmodule.c): scaled, compensated sum of squares with one
 * differential correction. Lossless steps use exact error-free transforms. */
static void dl_mul(double x, double y, double* hi, double* lo) {
  /* Veltkamp-Dekker split; exact product error without relying on FMA. */
  const double c = 134217729.0; /* 2^27 + 1 */
  double z = x * y, xx, yy, hx, tx, hy, ty;
  xx = c * x; hx = xx - (xx - x); tx = x - hx;
  yy = c * y; hy = yy - (yy - y); ty = y - hy;
  *hi = z;
  *lo = (((hx * hy - z) + hx * ty) + tx * hy) + tx * ty;
}

static double py_hypot2(double a, double b) {
  double vec[2], mx, scale, x, h, csum = 1.0, frac1 = 0.0, frac2 = 0.0, phi, plo, shi, slo;
  int max_e, i;
  vec[0] = fabs(a);
  vec[1] = fabs(b);
  mx = vec[0];
  if (vec[1] > mx) mx = vec[1];
  if (isinf(vec[0]) || isinf(vec[1])) return INFINITY;
  if (isnan(vec[0]) || isnan(vec[1])) return NAN;
  if (mx == 0.0) return mx;
  frexp(mx, &max_e);
  if (max_e < -1023) {
    return DBL_MIN * py_hypot2(vec[0] / DBL_MIN, vec[1] / DBL_MIN);
  }
  scale = ldexp(1.0, -max_e);
  for (i = 0; i < 2; i++) {
    x = vec[i] * scale;
    dl_mul(x, x, &phi, &plo);
    shi = csum + phi;
    slo = (csum - shi) + phi;
    csum = shi;
    frac1 += plo;
    frac2 += slo;
  }
  h = sqrt(csum - 1.0 + (frac1 + frac2));
  dl_mul(-h, h, &phi, &plo);
  shi = csum + phi;
  slo = (csum - shi) + phi;
  csum = shi;
  frac1 += plo;
  frac2 += slo;
  x = csum - 1.0 + (frac1 + frac2);
  h += x / (2.0 * h);
  return h / scale;
}

RILLE_EXPORT double rille_soil_hypot(double a, double b) { return py_hypot2(a, b); }

static double fraction(double value, double length, double modulus) {
  double x = fabs(value) * length / modulus;
  double f = x < 1e-6 ? x / 2 : 1.0 - (1.0 - exp(-x)) / x;
  return value > 0 ? f : (value < 0 ? -f : 0.0);
}

/* _ScalarSoil.__call__: out = (f_long, f_lat, s, tan_beta, z, L, capacity, traction, rolling). */
static void force_law(const rille_soil_params* p, double normal, double omega_r, double v_x,
                      double v_y, double* out) {
  double floor_v = p->floor_v;
  double z = py_min(pow(p->sink_scale * normal, p->sink_power), p->sink_cap);
  double length = p->length > 0 ? p->length : py_max(sqrt(2 * p->radius * z), 1e-4);
  double capacity = p->width * length * p->cohesion + normal * p->tan_phi;
  double scale = fabs(omega_r), s, tan_beta, f_long, f_lat, usage, rolling;
  scale = py_max(scale, fabs(v_x));
  scale = py_max(scale, floor_v);
  s = py_min(py_max((omega_r - v_x) / scale, -1.0), 1.0);
  tan_beta = v_y / py_max(fabs(v_x), floor_v);
  f_long = capacity * fraction(s, length, p->k_x);
  f_lat = -capacity * fraction(tan_beta, length, p->k_y);
  usage = py_hypot2(f_long, f_lat) / capacity;
  if (usage > 1.0) {
    f_long /= usage;
    f_lat /= usage;
  }
  rolling = -p->modulus * pow(z, p->n1) / p->n1 * py_min(py_max(v_x / floor_v, -1.0), 1.0);
  out[0] = f_long + rolling;
  out[1] = f_lat;
  out[2] = s;
  out[3] = tan_beta;
  out[4] = z;
  out[5] = length;
  out[6] = capacity;
  out[7] = f_long;
  out[8] = rolling;
}

RILLE_EXPORT void rille_soil_force_law(const rille_soil_params* p, double normal, double omega_r,
                                       double v_x, double v_y, double* out) {
  force_law(p, normal, omega_r, v_x, v_y, out);
}

/* SoilModel.apply. ``last`` (nwheel x 13, may be NULL) receives the diagnostics;
 * the return value is 1 when they are valid (Python ``last`` not None), else 0. */
static int apply(const rille_soil_params* p, const mjModel* m, mjData* d, double* last) {
  int nw = p->nwheel, ncon = d->ncon, k, row, any = 0, rows = 0;
  double load[RILLE_MAX_WHEELS], acc[RILLE_MAX_WHEELS][6];
  (void)m;
  for (row = 0; row < nw; row++) memset(d->xfrc_applied + 6 * p->body[row], 0, 6 * sizeof(mjtNum));
  if (ncon == 0) return 0;
  memset(load, 0, sizeof(load));
  memset(acc, 0, sizeof(acc));
  for (k = 0; k < ncon; k++) {
    const mjContact* c = d->contact + k;
    int g1 = c->geom[0], g2 = c->geom[1], address = c->efc_address, other;
    double f, sgn, *a;
    const double *pos, *n;
    if (address < 0 || (g1 != p->terrain && g2 != p->terrain)) continue;
    other = g1 == p->terrain ? g2 : g1;
    if (other < 0 || other >= p->ngeom) continue;
    row = p->row_of_geom[other];
    if (row < 0) continue;
    f = d->efc_force[address];
    if (f <= 0.0) continue;
    sgn = g1 == p->terrain ? f : -f;
    pos = c->pos;
    n = c->frame;
    a = acc[row];
    load[row] += f;
    a[0] += f * pos[0];
    a[1] += f * pos[1];
    a[2] += f * pos[2];
    a[3] += sgn * n[0];
    a[4] += sgn * n[1];
    a[5] += sgn * n[2];
  }
  for (row = 0; row < nw; row++) any |= load[row] != 0.0;
  if (!any) return 0;
  /* A per-wheel load transform (e.g. a future load_sharing="mean" mode: every
   * contacting wheel's soil-law load = mean over wheels with load > 0) belongs here,
   * after aggregation and before py_min(normal, max_load_n) below; mirror the Python
   * path for which load the contact point and diagnostics use. */
  if (last) memset(last, 0, (size_t)nw * RILLE_DETAIL * sizeof(double));
  for (row = 0; row < nw; row++) {
    int body = p->body[row];
    double normal = load[row], *a = acc[row], px, py, pz, nx, ny, nz, norm, ax, ay, az;
    double fx, fy, fz, share, lx, ly, lz, wx, wy, wz, vx, vy, vz, dx, dy, dz;
    double v_x, v_y, omega_r, out[9], f_long, f_lat, gx, gy, gz, rx, ry, rz;
    const double *xm, *cv, *hp, *cm, *ip;
    double* xf;
    if (normal <= 0.0) continue;
    px = a[0] / normal;
    py = a[1] / normal;
    pz = a[2] / normal;
    nx = a[3];
    ny = a[4];
    nz = a[5];
    norm = sqrt(nx * nx + ny * ny + nz * nz);
    if (norm == 0.0) norm = 1.0;
    nx = nx / norm;
    ny = ny / norm;
    nz = nz / norm;
    xm = d->xmat + 9 * body;
    ax = xm[1];
    ay = xm[4];
    az = xm[7];
    fx = ay * nz - az * ny;
    fy = az * nx - ax * nz;
    fz = ax * ny - ay * nx;
    share = sqrt(fx * fx + fy * fy + fz * fz);
    if (share < 1e-6) continue;
    fx = fx / share;
    fy = fy / share;
    fz = fz / share;
    lx = ny * fz - nz * fy;
    ly = nz * fx - nx * fz;
    lz = nx * fy - ny * fx;
    cv = d->cvel + 6 * body;
    wx = cv[0]; wy = cv[1]; wz = cv[2]; vx = cv[3]; vy = cv[4]; vz = cv[5];
    hp = d->xpos + 3 * body;
    cm = d->subtree_com + 3 * p->root[row];
    dx = hp[0] - cm[0];
    dy = hp[1] - cm[1];
    dz = hp[2] - cm[2];
    vx += wy * dz - wz * dy;
    vy += wz * dx - wx * dz;
    vz += wx * dy - wy * dx;
    v_x = vx * fx + vy * fy + vz * fz;
    v_y = vx * lx + vy * ly + vz * lz;
    omega_r = (wx * ax + wy * ay + wz * az) * p->radius;
    force_law(p, py_min(normal, p->max_load_n), omega_r, v_x, v_y, out);
    f_long = out[0] * share;
    f_lat = out[1] * share;
    gx = f_long * fx + f_lat * lx;
    gy = f_long * fy + f_lat * ly;
    gz = f_long * fz + f_lat * lz;
    ip = d->xipos + 3 * body;
    rx = px - ip[0];
    ry = py - ip[1];
    rz = pz - ip[2];
    xf = d->xfrc_applied + 6 * body;
    xf[0] = gx;
    xf[1] = gy;
    xf[2] = gz;
    xf[3] = ry * gz - rz * gy;
    xf[4] = rz * gx - rx * gz;
    xf[5] = rx * gy - ry * gx;
    rows++;
    if (last) {
      double* l = last + RILLE_DETAIL * row;
      l[0] = normal; l[1] = omega_r; l[2] = v_x; l[3] = v_y; l[4] = f_long; l[5] = f_lat;
      memcpy(l + 6, out + 2, 7 * sizeof(double));
    }
  }
  return rows > 0;
}

RILLE_EXPORT int rille_soil_apply(const rille_soil_params* p, const mjModel* m, mjData* d,
                                  double* last) {
  return apply(p, m, d, last);
}

/* SoilModel.step: refresh soil forces before each of ``nstep`` mj_step calls. */
RILLE_EXPORT int rille_soil_step(const rille_soil_params* p, const mjModel* m, mjData* d,
                                 int nstep, double* last) {
  int valid = 0, i;
  for (i = 0; i < nstep; i++) {
    valid = apply(p, m, d, last);
    p->mj_step(m, d);
  }
  return valid;
}
