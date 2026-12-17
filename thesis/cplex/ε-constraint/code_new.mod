/*********************************************
 * OPL 12.9.0.0 Model
 * Author: LINH
 * Creation Date: 23 Oct 2025 at 17:19:38
 *********************************************/
{int} I  = ...;
{int} I1 = ...;
{int} I2 = ...;
{int} K  = ...;
{int} V  = {0} union I;

tuple Arc { int i; int j; }
{Arc} A = { <i,j> | i in V, j in V : i != j };

int   q    = ...;
int   g    = ...;
int   r[I] = ...;
int   s[K] = [2,3,1];
float a[I] = ...;
float b[i in I] = 0.5;
float t[V][V] = ...;
float w    = ...;
float BIGM = ...;
int   E    = ...;
int   p[I][K] = ...;
float e_i[I] = ...;
float L_i[I] = ...;

float l[i in I] = (i in I1 ? 0 : 50 * r[i]);
float f[k in K] = 2 * s[k];

float u[I][K];
float v[I][K];

// ==== epsilon parameter (MUST be provided in .dat) ====
float epsSat = ...;     // satisfaction threshold
float epsTol = ...;     // small tolerance, e.g. 1e-6

dvar boolean x[I];
dvar boolean y[I][K];
dvar boolean z[A][K];
dvar float+  c[I][K];
dvar float+  dep[I][K];
float _tStart = 0;
float _tEnd   = 0;
float runTime = 0;

execute PRE_PROCESS {
  cplex.tilim = 600;
  _tStart = cplex.getCplexTime(); //unit:seconds

  for (var i in I)
    for (var k in K) {
      u[i][k] = (1.0 * r[i]) / (1.0 * s[k]);
      var ratio = (1.0 * s[k]) / (1.0 * r[i]);
      v[i][k] = ratio * ratio;
    }
}

dexpr float FixedCost     = sum(k in K) f[k] * (sum(ar in A: ar.i==0) z[ar][k]);
dexpr float TravelCost    = w * sum(k in K, ar in A) t[ar.i][ar.j] * z[ar][k];
dexpr float ServiceCost   = sum(i in I, k in K) u[i][k] * a[i] * v[i][k] * b[i] * y[i][k];
dexpr float OutsourceCost = sum(i in I2) l[i] * (1 - x[i]);

dexpr float TotalCost = FixedCost + ServiceCost + TravelCost + OutsourceCost;

dexpr float TotalSatisfaction =
  sum(i in I, k in K) y[i][k] * (p[i][k] + (s[k] - r[i]) / (1.0 * E));

minimize TotalCost;

subject to {
  // VIP must be served
  forall(i in I1) x[i] == 1;

  forall(i in I, k in K) y[i][k] <= x[i];

  forall(i in I) {
    sum(ar in A: ar.j==i) sum(k in K) z[ar][k] == x[i];
    sum(ar in A: ar.i==i) sum(k in K) z[ar][k] == x[i];
  }

  forall(i in I) sum(k in K) y[i][k] == x[i];

  forall(i in I, k in K) {
    y[i][k] == sum(ar in A: ar.j==i) z[ar][k];
    y[i][k] == sum(ar in A: ar.i==i) z[ar][k];
  }

  forall(k in K) sum(ar in A : ar.i==0) z[ar][k] <= 1;

  forall(i in V, k in K)
    sum(ar in A: ar.i==i) z[ar][k] == sum(ar in A: ar.j==i) z[ar][k];

  forall(i in I, k in K)
    c[i][k] >= t[0][i] - BIGM * (1 - sum(ar in A: ar.i==0 && ar.j==i) z[ar][k]);

  forall(k in K, ar in A: ar.i != 0 && ar.j != 0)
    c[ar.j][k] >= c[ar.i][k] + u[ar.i][k] * a[ar.i] + t[ar.i][ar.j]
                 - BIGM * (1 - z[ar][k]);

  forall(i in I, k in K)
    dep[i][k] >= c[i][k] + u[i][k] * a[i];

  forall(i in I, k in K) {
    e_i[i] * y[i][k] <= c[i][k];
    c[i][k] <= L_i[i] + BIGM * (1 - y[i][k]);
  }

  forall(i in I, k in K) {
    (s[k] - r[i]) + BIGM * (1 - y[i][k]) >= 0;
    (s[k] - r[i]) - E - BIGM * (1 - y[i][k]) <= 0;
  }

  forall(i in I) {
    r[i] <= sum(k in K) y[i][k] * s[k] + BIGM * (1 - x[i]);
    r[i] >= sum(k in K) y[i][k] * s[k] - E - BIGM * (1 - x[i]);
  }

  sum(i in I) x[i] <= g;
  forall(k in K) sum(i in I) y[i][k] <= q;

  // ===== epsilon-constraint (manual) =====
  TotalSatisfaction + epsTol >= epsSat;
}

execute {
  _tEnd = cplex.getCplexTime();
  runTime = _tEnd - _tStart;
  writeln("Run time (sec) = ", runTime);
  writeln("epsSat = ", epsSat);
  writeln("TotalCost = ", TotalCost);
  writeln("TotalSatisfaction = ", TotalSatisfaction);
  writeln("FixedCost = ", FixedCost,
          " TravelCost = ", TravelCost,
          " ServiceCost = ", ServiceCost,
          " OutsourceCost = ", OutsourceCost);
// Outsource report 
  var nOut = 0;

  writeln("------ Outsource report ------");

  // count outsourced in I2 (x[i] = 0)
  for (var i in I2) {
    if (x[i] < 0.5) nOut++;
  }
  writeln("Number of outsourced patients (i in I2, x[i]=0) = ", nOut);

  // list outsourced patient IDs
  writeln("Outsourced patient IDs:");
  for (var i in I2) {
    if (x[i] < 0.5) {
      writeln("  i = ", i);
    }
  }

  writeln("------------------------------");
}

