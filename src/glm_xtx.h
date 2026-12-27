#pragma once

#include "../inst/include/glm.h"

// Only the design products change. The base solver still owns the IRLS
// state, Cholesky factorization, step halving and convergence checks.
class glm_xtx final : public glm {
    Rcpp::Function times, moments;

    void update_eta() override {
        Eigen::VectorXd xb = Rcpp::as<Eigen::VectorXd>(times(beta));
        if (xb.size() != nobs) Rcpp::stop("invalid XtX product length");
        eta = xb + offset;
    }

    void accumulate_normal_equations() override {
        Rcpp::List m = moments(z, w.cwiseProduct(w).eval());
        XtWX_buf = Rcpp::as<Eigen::MatrixXd>(m["xtwx"]);
        Xtwz_buf = Rcpp::as<Eigen::VectorXd>(m["xtwy"]);
        if (XtWX_buf.rows() != nvars || XtWX_buf.cols() != nvars || Xtwz_buf.size() != nvars)
            Rcpp::stop("invalid XtX moments");
    }

    // Reuse solve_wls at the fitted mean instead of the dense information pass.
    void finalize_inference(int iter) override {
        GlmBase<Eigen::VectorXd, Eigen::MatrixXd>::finalize_inference(iter);
    }

public:
    // The empty design gives Eigen the coefficient count without allocating n*p.
    glm_xtx(Rcpp::List ops, Eigen::Index p, const Map<VectorXd>& y,
            const Map<VectorXd>& weights, const Map<VectorXd>& offset,
            Function& variance, Function& mu_eta, Function& linkinv, Function& dev_resids,
            Function& valideta, Function& validmu, double tol, int maxit, int type,
            int family, const fglm::FamilyParams& params)
        : glm(MatrixXd(0, p), y, weights, offset, variance, mu_eta, linkinv, dev_resids,
              valideta, validmu, tol, maxit, type, false, family, params),
          times(ops["times"]), moments(ops["moments"]) {
        if ((type != 2 && type != 3) ||
            (family != fglm::FAM_BINOMIAL_LOGIT && family != fglm::FAM_POISSON_LOG))
            Rcpp::stop("unsupported XtX solver or family");
    }
};
