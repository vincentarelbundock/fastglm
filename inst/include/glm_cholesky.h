#ifndef FASTGLM_GLM_CHOLESKY_H
#define FASTGLM_GLM_CHOLESKY_H

#include "families.h"

namespace fglm {

// Both dense designs and XtX supply a dense Gram matrix. The solver
// consumes its lower triangle and never needs the design itself.
struct DenseCholesky {
    Eigen::LLT<Eigen::MatrixXd> llt;
    Eigen::LDLT<Eigen::MatrixXd> ldlt;
    Eigen::MatrixXd gram;
    Eigen::VectorXd rhs;

    explicit DenseCholesky(int p) : gram(p, p), rhs(p) {}

    void factorize(int type)
    {
        bool unusable;
        if (type == 2) {
            llt.compute(gram.selfadjointView<Eigen::Lower>());
            unusable = llt.info() != Eigen::Success || llt.rcond() < 1e-12;
        } else {
            ldlt.compute(gram.selfadjointView<Eigen::Lower>());
            unusable = ldlt_unusable(ldlt);
        }
        if (unusable)
            Rcpp::stop(
                "Cholesky factorization is singular or ill-conditioned; use method = 'qr' or 'auto'.");
    }

    void factorize_and_solve(int type, int& rank, Eigen::VectorXd& beta)
    {
        factorize(type);
        if (type == 2) {
            beta = llt.solve(rhs);
        } else {
            const Eigen::ArrayXd d = ldlt.vectorD();
            const double cutoff = d.maxCoeff() * (std::numeric_limits<double>::epsilon() * d.size());
            // Same pivot rule as fastglm's original Dplus().
            rank = 0;
            for (Eigen::Index j = 0; j < d.size(); ++j) {
                const double inverse = d[j] < cutoff ? 0.0 : 1.0 / d[j];
                if (inverse != 0.0) ++rank;
            }
            beta = ldlt.solve(rhs);
        }
    }

    void covariance(int type, Eigen::MatrixXd& out) const
    {
        Eigen::MatrixXd identity = Eigen::MatrixXd::Identity(gram.rows(), gram.cols());
        if (type == 2)
            out = llt.solve(identity);
        else
            out = ldlt.solve(identity);
    }

    double decrement(const Eigen::VectorXd& delta) const
    {
        return delta.dot(gram.selfadjointView<Eigen::Lower>() * delta);
    }
};

} // namespace fglm

#endif
