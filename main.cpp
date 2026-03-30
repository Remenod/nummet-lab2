#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <iomanip>

// Algorithm thresholds and safety limits
constexpr int MAX_ITER_HARD_CAP = 50000;
constexpr int STAGNATION_WINDOW = 60;
constexpr double DIVERGENCE_RATIO = 1e8;
constexpr double STAGNATION_EPS = 1e-14;
constexpr double EPSILON = 1e-12;

// Represents the final state of the iterative solver
enum class solver_status
{
    CONVERGED,
    STAGNATION_DETECTED,
    DIVERGENCE_DETECTED,
    NEAR_ZERO_DIAGONAL,
    ITERATION_BUDGET_EXHAUSTED
};

// Stores the complete output of the solver
struct solver_result
{
    solver_status status;
    int iterations_taken;
    bool was_transformed;
    std::vector<double> X;
    std::vector<double> residuals;
    double max_res;
};

// Checks if the matrix has strict diagonal dominance, which guarantees convergence
static bool check_diagonal_dominance(const std::vector<std::vector<double>> &A)
{
    int n = A.size();
    for (int i = 0; i < n; i++)
    {
        double diag = std::abs(A[i][i]);
        double off = 0;
        for (int j = 0; j < n; j++)
            if (i != j)
                off += std::abs(A[i][j]);
        if (diag <= off)
            return false;
    }
    return true;
}

// Computes the convergence parameter 'q' to estimate the required number of iterations
static double compute_q(const std::vector<std::vector<double>> &A, double eps)
{
    int n = A.size();
    double q = 0;
    for (int i = 0; i < n; i++)
    {
        double diag = std::abs(A[i][i]);
        if (diag < eps)
            return INFINITY;
        double off = 0;
        for (int j = 0; j < n; j++)
            if (i != j)
                off += std::abs(A[i][j]);
        q = std::max(q, off / diag);
    }
    return q;
}

// Estimates the maximum iterations based on the 'q' parameter and target precision
static int estimate_iter(double q)
{
    if (q >= 1.0 || std::isinf(q))
        return MAX_ITER_HARD_CAP;
    int theoretical = (int)(std::log(EPSILON) / std::log(q) * 3);
    return std::max(100, std::min(theoretical, MAX_ITER_HARD_CAP));
}

// Transforms the system Ax = b into the normal equations (A^T * A)x = A^T * b
// This makes the matrix Symmetric Positive Definite (SPD), ensuring convergence
static void transform_to_spd(const std::vector<std::vector<double>> &A, const std::vector<double> &b,
                             std::vector<std::vector<double>> &AtA, std::vector<double> &Atb)
{
    int n = A.size();
    AtA.assign(n, std::vector<double>(n, 0.0));
    Atb.assign(n, 0.0);

    for (int i = 0; i < n; i++)
    {
        for (int j = 0; j < n; j++)
        {
            for (int k = 0; k < n; k++)
            {
                AtA[i][j] += A[k][i] * A[k][j];
            }
        }
        for (int k = 0; k < n; k++)
        {
            Atb[i] += A[k][i] * b[k];
        }
    }
}

// Core iterative solver using a relaxation method
static solver_status relaxation(
    const std::vector<std::vector<double>> &A,
    const std::vector<double> &b,
    std::vector<double> &X,
    int max_iter,
    int &iterations_taken)
{
    int n = b.size();
    std::vector<double> delta(n); // Residuals vector

    // Initialize residuals and solution
    for (int i = 0; i < n; i++)
    {
        delta[i] = b[i];
        X[i] = 0.0;
    }

    double initial_max = 0;
    for (double d : delta)
        initial_max = std::max(initial_max, std::abs(d));

    double prev_max = initial_max;
    int stagnation_count = 0;

    for (int iter = 0; iter < max_iter; iter++)
    {
        // Find the index 'k' with the maximum absolute residual
        int k = 0;
        double maxD = std::abs(delta[0]);
        for (int i = 1; i < n; i++)
        {
            if (std::abs(delta[i]) > maxD)
            {
                maxD = std::abs(delta[i]);
                k = i;
            }
        }

        // Check for successful convergence
        if (maxD < EPSILON)
        {
            iterations_taken = iter + 1;
            return solver_status::CONVERGED;
        }

        // Detect if the algorithm has stopped improving the solution (stagnation)
        double improvement = prev_max - maxD;
        if (improvement < STAGNATION_EPS)
            stagnation_count++;
        else
            stagnation_count = 0;

        if (stagnation_count >= STAGNATION_WINDOW)
        {
            iterations_taken = iter + 1;
            return solver_status::STAGNATION_DETECTED;
        }

        // Prevent infinite numerical growth if the solution diverges
        if (iter > 10 && initial_max > 0 && maxD > initial_max * DIVERGENCE_RATIO)
        {
            iterations_taken = iter + 1;
            return solver_status::DIVERGENCE_DETECTED;
        }

        if (std::abs(A[k][k]) < EPSILON)
        {
            iterations_taken = iter + 1;
            return solver_status::NEAR_ZERO_DIAGONAL;
        }

        prev_max = maxD;

        // Perform the relaxation step: update X[k] and adjust all related residuals
        double dx = delta[k] / A[k][k];
        X[k] += dx;

        for (int i = 0; i < n; i++)
            delta[i] -= A[i][k] * dx;
    }

    iterations_taken = max_iter;
    return solver_status::ITERATION_BUDGET_EXHAUSTED;
}

// Orchestrates the solving process: checks properties, transforms if needed, and runs the solver
static solver_result solve_system(const std::vector<std::vector<double>> &A, const std::vector<double> &b)
{
    int n = b.size();
    solver_result res;

    // Check matrix properties and prepare working copies
    res.was_transformed = !check_diagonal_dominance(A);
    std::vector<std::vector<double>> work_A = A;
    std::vector<double> work_b = b;

    // Apply SPD transformation if the original matrix lacks diagonal dominance
    if (res.was_transformed)
        transform_to_spd(A, b, work_A, work_b);

    double q = compute_q(work_A, EPSILON);
    int max_iter = estimate_iter(q);

    // Run the iterative solver
    res.X.assign(n, 0.0);
    res.status = relaxation(work_A, work_b, res.X, max_iter, res.iterations_taken);

    // Calculate final residuals based on the ORIGINAL matrix A and vector b
    res.residuals.assign(n, 0.0);
    res.max_res = 0;
    for (int i = 0; i < n; i++)
    {
        double sum = 0;
        for (int j = 0; j < n; j++)
            sum += A[i][j] * res.X[j];

        res.residuals[i] = std::abs(sum - b[i]);
        if (res.residuals[i] > res.max_res)
            res.max_res = res.residuals[i];
    }

    return res;
}

// Output helper for warnings
static void print_solver_warnings(bool was_transformed)
{
    if (was_transformed)
    {
        std::cerr << "\033[33m"
                  << "Warning: Matrix lacks diagonal dominance.\n"
                  << "Transforming to Symmetric Positive Definite (A^T * A) to guarantee convergence...\n"
                  << "\033[0m";
    }
    else
    {
        std::cout << "\033[32m"
                  << "Matrix has strict diagonal dominance.\n"
                  << "\033[0m";
    }
}

// Output helper for the final algorithm status
static void print_solver_status(solver_status code, int iter)
{
    switch (code)
    {
    case solver_status::CONVERGED:
        std::cout << "\033[32m"
                  << "\nConverged successfully at iteration " << iter << ".\n"
                  << "\033[0m";
        break;
    case solver_status::STAGNATION_DETECTED:
        std::cerr << "\033[31m"
                  << "\nStagnation detected at iteration " << iter << ".\n"
                  << "Algorithm stopped improving the solution.\n"
                  << "\033[0m";
        break;
    case solver_status::DIVERGENCE_DETECTED:
        std::cerr << "\033[31m"
                  << "\nDivergence detected at iteration " << iter << ".\n"
                  << "The error is growing excessively.\n"
                  << "\033[0m";
        break;
    case solver_status::NEAR_ZERO_DIAGONAL:
        std::cerr << "\033[31m"
                  << "\nNear-zero diagonal element encountered at iteration " << iter << ".\n"
                  << "Division by zero prevented.\n"
                  << "\033[0m";
        break;
    case solver_status::ITERATION_BUDGET_EXHAUSTED:
        std::cerr << "\033[33m"
                  << "\nIteration budget exhausted (" << iter << " iterations).\n"
                  << "Solution may not be fully accurate.\n"
                  << "\033[0m";
        break;
    }
}

// Output helper for the roots and residuals
static void print_results(const solver_result &res)
{
    std::cout << "\nResults:\n";
    for (size_t i = 0; i < res.X.size(); i++)
    {
        std::cout << "x[" << i + 1 << "] = " << std::setprecision(10) << res.X[i]
                  << "\033[90m"
                  << "  (δ: " << res.residuals[i] << ")\n"
                  << "\033[0m";
    }
    std::cout << "\033[90m"
              << "\nmax|δ| = " << res.max_res << "\n"
              << "\033[0m";
}

int main()
{
    int n;
    std::cout << "Enter number of variables:\n";
    if (!(std::cin >> n) || n <= 0)
        return 1;

    std::vector<std::vector<double>> A(n, std::vector<double>(n));
    std::vector<double> b(n);

    std::cout << "Enter matrix A row by row:\n";
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            std::cin >> A[i][j];

    std::cout << "Enter vector b:\n";
    for (int i = 0; i < n; i++)
        std::cin >> b[i];

    std::cout << "\n";

    solver_result res = solve_system(A, b);

    print_solver_warnings(res.was_transformed);
    print_solver_status(res.status, res.iterations_taken);

    // Print results only if we have a valid or partially valid solution
    if (res.status == solver_status::CONVERGED || res.status == solver_status::ITERATION_BUDGET_EXHAUSTED)
    {
        print_results(res);
    }

    return (res.status == solver_status::CONVERGED) ? 0 : 1;
}