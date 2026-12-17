/*********************************************
 * OPL 12.9.0.0 Model
 * Author: LINH
 * Creation Date: 23 Oct 2025 at 17:19:38
 *********************************************/
{int} I = ...;
{int} I1 = ...;
{int} I2 = ...;
{int} K = ...;
{int} V = {0} union I;

tuple Arc { int i; int j; }
{Arc} A = { <i,j> | i in V, j in V : i != j };

int q = ...;
int g = ...;
int r[I] = ...;
int s[K] = [2,3,1,3,1,2];
float a[I] = ...;
float b[i in I] = 0.5;
float t[V][V] = ...;
float w = ...;
float BIGM = ...;
int E = ...;
int p[I][K] = ...;
float e_i[I] = ...;
float L_i[I] = ...;
float l[i in I] = (i in I1 ? 0 : 50 * r[i]);
float f[k in K] = 2 * s[k];
float u[I][K];
float v[I][K];

dvar boolean x[I];
dvar boolean y[I][K];
dvar boolean z[A][K];
dvar float+ c[I][K];
dvar float+ dep[I][K];

execute PRE_PROCESS {
  for(var i in I) {
    for(var k in K) {
      u[i][k] = (1.0 * r[i]) / (1.0 * s[k]);
      v[i][k] = ((1.0 * s[k]) / (1.0 * r[i])) * ((1.0 * s[k]) / (1.0 * r[i]));
    }
  }
}

dexpr float FixedCost = sum(k in K) f[k] * (sum(ar in A: ar.i==0) z[ar][k]);
dexpr float TravelCost = w * sum(k in K, ar in A) t[ar.i][ar.j] * z[ar][k];
dexpr float ServiceCost = sum(i in I, k in K) u[i][k] * a[i] * v[i][k] * b[i] * y[i][k];
dexpr float OutsourceCost = sum(i in I2) l[i] * (1 - x[i]);

dexpr float TotalCost = FixedCost + ServiceCost + TravelCost + OutsourceCost;

dexpr float TotalSatisfaction = sum(i in I, k in K)
  y[i][k] * (p[i][k] + (s[k] - r[i]) / E);

// Lexicographic controls 
int LexMode = ...;        // 1 is min cost, 2 is max sat given cost*, 3 is max sat, 4 is min cost given sat*
float CostStar = ...;     // dùng cho LexMode:2
float SatStar  = ...;     // dùng cho LexMode:4
float epsFix   = ...;     

dexpr float ObjLex =
  (LexMode==1 || LexMode==4) ? TotalCost : -TotalSatisfaction;

minimize ObjLex;


subject to {
  forall(i in I1)
    x[i] == 1;

  forall(i in I, k in K)
    y[i][k] <= x[i];

  forall(i in I) {
    sum(ar in A: ar.j==i) sum(k in K) z[ar][k] == x[i];
    sum(ar in A: ar.i==i) sum(k in K) z[ar][k] == x[i];
  }

  forall(i in I)
    sum(k in K) y[i][k] == x[i];

  forall(i in I, k in K) {
    y[i][k] == sum(ar in A: ar.j==i) z[ar][k];
    y[i][k] == sum(ar in A: ar.i==i) z[ar][k];
  }

  forall(k in K)
    sum(ar in A : ar.j==0) z[ar][k] <= 1;

  forall(i in V, k in K)
    sum(ar in A: ar.i==i) z[ar][k] == sum(ar in A: ar.j==i) z[ar][k];

  forall(i in I, k in K)
    c[i][k] >= t[0][i] - BIGM * (1 - sum(ar in A: ar.i==0 && ar.j==i) z[ar][k]);

  forall(k in K, ar in A: ar.i != 0 && ar.j != 0)
    c[ar.j][k] >= c[ar.i][k] + u[ar.i][k] * a[ar.i] + t[ar.i][ar.j] - BIGM * (1 - z[ar][k]);

  forall(i in I, k in K)
    dep[i][k] >= c[i][k] + u[i][k] * a[i];

  forall(k in K)
    sum(ar in A: ar.i==0) z[ar][k] <= 1;

  forall(i in I, k in K) {
    e_i[i] * y[i][k] <= c[i][k];
    c[i][k] <= L_i[i] + BIGM * (1 - y[i][k]);
  }

  forall(i in I, k in K) {
    (s[k] - r[i]) + BIGM * (1 - y[i][k]) >= 0;
    (s[k] - r[i]) - E - BIGM * (1 - y[i][k]) <= 0;
  }

  // Constraint 19
  forall(i in I) {
    r[i] <= sum(k in K) y[i][k]*s[k] + BIGM*(1 - x[i]);
    r[i] >= sum(k in K) y[i][k]*s[k] - E - BIGM*(1 - x[i]);
  }

  // Constraint 20
  sum(i in I) x[i] <= g;

  forall(k in K)
    sum(i in I) y[i][k] <= q;

  // Lexicographic fixing constraints 
  if (LexMode == 2) {
    // Step 2: maximize satisfaction but keep cost optimal (within eps)
    TotalCost <= CostStar + epsFix;
  }

  if (LexMode == 4) {
    // Step 4: minimize cost but keep satisfaction optimal (within eps)
    TotalSatisfaction >= SatStar - epsFix;
  }
}

/***** REPORTS *****/
execute {
  cplex.tilim = 600;

  var ofile = new IloOplOutputFile("results.txt");

  // SUMMARY
  ofile.writeln("=== SUMMARY ===");
  ofile.writeln("LexMode = ", LexMode);
  ofile.writeln("ObjLex (min) = ", ObjLex);
  ofile.writeln("TotalCost = ", TotalCost);
  ofile.writeln("  FixedCost     = ", FixedCost);
  ofile.writeln("  TravelCost    = ", TravelCost);
  ofile.writeln("  ServiceCost   = ", ServiceCost);
  ofile.writeln("  OutsourceCost = ", OutsourceCost);
  ofile.writeln("TotalSatisfaction = ", TotalSatisfaction);
  ofile.writeln("");

  // Depot leaves per caregiver
  ofile.writeln("=== Depot leaves per caregiver (sum_j z_{0->j,k}) ===");
  for (var k in K) {
    var leave = 0;
    for (var ar in A) if (ar.i == 0 && z[ar][k] > 0.5) leave++;
    ofile.writeln("k=", k, ": ", leave);
  }
  ofile.writeln("");

  // Assignments
  ofile.writeln("=== ASSIGNMENTS (i,k,c_ik,dep_ik) ===");
  ofile.writeln("i,k,c_ik,dep_ik");
  for (var i in I) for (var k in K)
    if (y[i][k] > 0.5) ofile.writeln(i, ",", k, ",", c[i][k], ",", dep[i][k]);
  ofile.writeln("");

  // Outsourced
  ofile.writeln("=== OUTSOURCED (i in I2 with x[i]=0) ===");
  for (var i in I2) if (x[i] < 0.5) ofile.writeln(i);
  ofile.writeln("");

  // Routes
  ofile.writeln("=== ROUTES (arcs used per caregiver) ===");
  for (var k in K) {
    ofile.writeln("k=", k, ":");
    var any = 0;
    for (var ar in A) if (z[ar][k] > 0.5) { ofile.writeln("  ", ar.i, " -> ", ar.j); any = 1; }
    if (any == 0) ofile.writeln("  (no route)");
  }
  ofile.writeln("");

  // CSV: arcs
  ofile.writeln("=== CSV: z_arcs ===");
  ofile.writeln("k,i,j,arc_used");
  for (var k in K) for (var ar in A)
    if (z[ar][k] > 0.5) ofile.writeln(k, ",", ar.i, ",", ar.j, ",", 1);

  // Breakdown
  ofile.writeln("");
  ofile.writeln("=== BREAKDOWN: served pairs (i,k) ===");
  ofile.writeln("i,k,p_ik,(s-r)/E,contrib,e_i,L_i,c_ik,dep_ik,start_slack,end_slack");
  for (var i in I) for (var k in K) if (y[i][k] > 0.5) {
    var skillTerm  = (s[k] - r[i]) / (1.0*E);
    var contrib    = p[i][k] + skillTerm;
    var startSlack = c[i][k] - e_i[i];
    var endSlack   = L_i[i]  - c[i][k];
    ofile.writeln(i, ",", k, ",",
                  p[i][k], ",", skillTerm, ",", contrib, ",",
                  e_i[i], ",", L_i[i], ",",
                  c[i][k], ",", dep[i][k], ",",
                  startSlack, ",", endSlack);
  }

  ofile.close();
}
 