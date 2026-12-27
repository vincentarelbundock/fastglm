#ifndef GLM_H
#define GLM_H

#include "glm_matrix.h"
#include "glm_cholesky.h"
#include "prepared_glm.h"

using Eigen::ArrayXd;
using Eigen::FullPivHouseholderQR;
using Eigen::ColPivHouseholderQR;
using Eigen::ComputeThinU;
using Eigen::ComputeThinV;
using Eigen::HouseholderQR;
using Eigen::JacobiSVD;
using Eigen::BDCSVD;
using Eigen::LDLT;
using Eigen::LLT;
using Eigen::Lower;
using Eigen::Map;
using Eigen::MatrixXd;
using Eigen::SelfAdjointEigenSolver;
using Eigen::SelfAdjointView;
using Eigen::TriangularView;
using Eigen::VectorXd;
using Eigen::Upper;
using Eigen::EigenBase;

// Eigen 5 takes the SVD computation options as a class template parameter and
// deprecates passing them to compute(); Eigen 3.4 has no such parameter.
#if EIGEN_VERSION_AT_LEAST(3, 4, 90)
typedef BDCSVD<MatrixXd, ComputeThinU | ComputeThinV> ThinBDCSVD;
inline void compute_thin_svd(ThinBDCSVD &svd, const MatrixXd &x) { svd.compute(x); }
#else
typedef BDCSVD<MatrixXd> ThinBDCSVD;
inline void compute_thin_svd(ThinBDCSVD &svd, const MatrixXd &x) { svd.compute(x, ComputeThinU | ComputeThinV); }
#endif

class glm : public GlmMatrix<Eigen::Ref<const Eigen::MatrixXd>>
{
protected:
    typedef double Double;
    typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> Matrix;
    typedef Eigen::Matrix<double, Eigen::Dynamic, 1> Vector;
    typedef Eigen::Map<const Matrix> MapMat;
    typedef Eigen::Map<const Vector> MapVec;
    typedef const Eigen::Ref<const Matrix> ConstGenericMatrix;
    typedef const Eigen::Ref<const Vector> ConstGenericVector;
    typedef Eigen::SparseMatrix<double> SpMat;
    typedef Eigen::SparseVector<double> SparseVector;
    
    typedef MatrixXd::Index                                 Index;
    typedef MatrixXd::Scalar                                Scalar;
    typedef MatrixXd::RealScalar                            RealScalar;
    typedef ColPivHouseholderQR<MatrixXd>::PermutationType  Permutation;
    typedef Permutation::IndicesType                        Indices;
    
    FullPivHouseholderQR<MatrixXd> FPQR;
    ColPivHouseholderQR<MatrixXd> PQR;
    ThinBDCSVD bSVD;
    HouseholderQR<MatrixXd> QR;
    fglm::DenseCholesky chol;
    JacobiSVD<MatrixXd>  UDV;
    
    SelfAdjointEigenSolver<MatrixXd> eig;
    
    Permutation                  Pmat;
    MatrixXd                     Rinv;
    VectorXd                     effects;

    // Pre-allocated solver workspace, reused across IRLS iterations.
    // Avoids one n*p alloc and one n alloc per iteration in solve_wls().
    // For method 2/3 (except dense bias-reduced fits), WX is left empty -- we
    // accumulate X'WX and X'Wz directly via row-block kernels and never
    // materialize the n*p product.
    MatrixXd                     WX;     // w.asDiagonal() * X (dense path only)
    VectorXd                     wz;     // w .* z
    MatrixXd                     block_buf;    // row-block workspace for the fused X'WX kernel
    VectorXd                     wz_block_buf;
    fglm::RowBlockPool           block_pool;   // row-block workspaces of the threaded kernels
    bool                         use_streaming;
    VectorXd                     streaming_gamma_adjustment;
    const PreparedGlmInfo*       prepared_info;
    
    RealScalar threshold() const
    {
        return numeric_limits<double>::epsilon() * nvars;
    }

    // X' W X (lower triangle) from the pre-multiplied WX = w * X, summed over
    // fixed row blocks by the deterministic reductions (chunk_source.h).
    void update_XtWX()
    {
        fglm::accumulate_crossprod_blocked(WX, chol.gram, -1, &block_pool);
    }

    // WX = w * X, formed over fixed row blocks (in parallel when there are
    // several). Each entry is a single product, so the split does not change
    // it.
    void form_WX()
    {
        if (WX.rows() != nobs || WX.cols() != nvars) WX.resize(nobs, nvars);
        fglm_par::parallel_blocks(nobs, fglm::default_chunk_rows(), [&](Eigen::Index r, Eigen::Index k) {
            WX.middleRows(r, k).noalias() = w.segment(r, k).asDiagonal() * X.middleRows(r, k);
        });
    }

    // WX' v summed over fixed row blocks.
    VectorXd WX_adjoint_times(const VectorXd& v)
    {
        VectorXd out;
        fglm::accumulate_xtv_blocked(WX, v, out, -1, &block_pool);
        return out;
    }

    // Whether X'WX and X'Wz are accumulated from row blocks of X without
    // forming the weighted design: Cholesky methods, except dense
    // bias-reduced fits, whose exact leverages need WX.
    static bool blocked_normal_equations(int type_, bool is_big_matrix_, bool firth_flag)
    {
        return (type_ == 2 || type_ == 3) && (is_big_matrix_ || !firth_flag);
    }

    virtual void update_eta() override
    {
        binomial_current=false;
        // eta <- drop(x %*% beta) + offset, over fixed row blocks
        fglm::apply_X_streamed(X, beta, offset, eta);
    }
    
    void update_w() override
    {
        // The sqrt-link derivative is floored near zero. In that exceptional
        // region Poisson working weights cease to be constant.
        if (fam_code == fglm::FAM_POISSON_SQRT && constant_weights &&
            ((weights.array() > 0) &&
             (eta.array().abs() < std::numeric_limits<double>::epsilon()/2)).any()) {
            constant_weights = false;
            factor_ready = false;
            if (prepared_info) {
                prepared_info = nullptr;
                if (!use_streaming) WX.resize(nobs,nvars);
            }
        }
        GlmMatrix::update_w();
    }

    bool can_reuse_factorization() override
    {
        return !firth_ && !prepared_info && get_rank() == nvars;
    }
    double fisher_decrement() override
    {
        if (firth_ || prepared_info || !(type == 2 || type == 3) ||
            chol.gram.rows() != nvars) return std::numeric_limits<double>::quiet_NaN();
        return chol.decrement(beta - beta_prev);
    }

    void apply_boundary_step(int iter) override
    {
        if (!boundary_eligible(iter)) return;
        // Row blocks of the design with the current working values (z and w
        // are at beta_prev, from this iteration's weighted least squares).
        const VectorXd off = offset;
        fglm::BlockSource blocks = [&](const fglm::BlockFn& fn, bool need_working) {
            const int B = 4096;
            for (int s0 = 0; s0 < nobs; s0 += B) {
                const int nb = std::min(B, nobs - s0);
                const VectorXd ob = off.segment(s0, nb);
                if (need_working) {
                    const VectorXd zb = z.segment(s0, nb), wb = w.segment(s0, nb);
                    fn(s0, X.middleRows(s0, nb), ob, &zb, &wb);
                } else fn(s0, X.middleRows(s0, nb), ob, nullptr, nullptr);
            }
        };
        solve_boundary(blocks);
    }

    // Solve the expected-information system without rebuilding its factor.
    VectorXd information_solve(const VectorXd& rhs) override
    {
        if (prepared_info) return prepared_info->solve(rhs);
        if (type == 2) return chol.llt.solve(rhs);
        if (type == 3) return chol.ldlt.solve(rhs);
        if (type == 5) {
            VectorXd v = bSVD.matrixV().adjoint()*rhs;
            for (int j=0;j<v.size();++j)
                v[j] = j < rank ? v[j]/std::pow(bSVD.singularValues()[j],2) : 0;
            return bSVD.matrixV()*v;
        }
        MatrixXd R;
        if (type == 0) R = PQR.matrixQR().topLeftCorner(rank,rank).template triangularView<Upper>();
        else if (type == 1) R = QR.matrixQR().topLeftCorner(rank,rank).template triangularView<Upper>();
        else R = FPQR.matrixQR().topLeftCorner(rank,rank).template triangularView<Upper>();
        VectorXd b = (type == 0 || type == 4) ? VectorXd(Pmat.transpose()*rhs) : rhs;
        VectorXd first = R.transpose().triangularView<Lower>().solve(b.head(rank));
        VectorXd result = VectorXd::Zero(nvars);
        result.head(rank) = R.triangularView<Upper>().solve(first);
        return (type == 0 || type == 4) ? VectorXd(Pmat*result) : result;
    }

    VectorXd information_diagonal()
    {
        if (prepared_info) return prepared_info->lower.array().square().rowwise().sum().matrix();
        if (type == 2) {
            MatrixXd lower = chol.llt.matrixL();
            return lower.array().square().rowwise().sum().matrix();
        }
        if (type == 3) return chol.gram.diagonal();
        if (type == 5) return bSVD.matrixV().array().square().matrix()*bSVD.singularValues().array().square().matrix();
        MatrixXd R;
        if (type == 0) R = PQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>();
        else if (type == 1) R = QR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>();
        else R = FPQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>();
        VectorXd d = R.array().square().colwise().sum().transpose().matrix();
        return (type == 0 || type == 4) ? VectorXd(Pmat*d) : d;
    }

    double information_quadratic(const VectorXd& delta) override
    {
        if (prepared_info) return (prepared_info->lower.transpose()*delta).squaredNorm();
        if (type == 2) return (chol.llt.matrixL().transpose()*delta).squaredNorm();
        if (type == 3) return delta.dot(chol.gram.selfadjointView<Lower>()*delta);
        if (type == 5)
            return (bSVD.singularValues().array()*(bSVD.matrixV().adjoint()*delta).array()).square().sum();
        VectorXd d = (type == 0 || type == 4) ? VectorXd(Pmat.transpose()*delta) : delta;
        if (type == 0) return (PQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>()*d).squaredNorm();
        if (type == 1) return (QR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>()*d).squaredNorm();
        return (FPQR.matrixQR().topLeftCorner(nvars,nvars).triangularView<Upper>()*d).squaredNorm();
    }

    // Generalized Firth / AS_mean bias-reducing penalty for arbitrary GLM
    // families.  Supports all decomposition types on the dense path and
    // streaming (big.matrix) via lagged leverages.
    //
    // The AS_mean adjustment shifts the working response by
    //   ξ_i = φ · h_i · (d²μ/dη²)_i · V(μ_i) / (2 · pw_i · (dμ/dη)³_i)
    // where h_i is the leverage diagonal of the hat matrix.
    //
    // Dense path: exact leverages from the current iteration's decomposition.
    // Streaming path: lagged leverages from A_prev = (X'WX)^{-1} of the
    //   previous iteration.  The fixed point is identical.

    // Compute d²μ/dη² for all observations.
    void compute_d2mu(Eigen::ArrayXd &d2mu)
    {
        const double eps = std::numeric_limits<double>::epsilon();
        if (fam_code >= 0) {
            Eigen::Map<const Eigen::ArrayXd> e(eta.data(), eta.size());
            Eigen::Map<const Eigen::ArrayXd> m(mu.data(), mu.size());
            Eigen::Map<const Eigen::ArrayXd> d(mu_eta.data(), mu_eta.size());
            fglm::d2mu_deta2(fam_code, fam_params, e, m, d, d2mu);
        } else {
            const double h = std::pow(eps, 1.0 / 3.0);
            VectorXd eta_p = eta.array() + h;
            VectorXd eta_m = eta.array() - h;
            NumericVector dmu_p = mu_eta_fun(eta_p);
            NumericVector dmu_m = mu_eta_fun(eta_m);
            for (int i = 0; i < nobs; ++i)
                d2mu[i] = (dmu_p[i] - dmu_m[i]) / (2.0 * h);
        }
    }

    // Estimate the dispersion φ (1 for binomial/Poisson).
    double compute_firth_phi() override
    {
        if(fglm::bounded_firth_predictors(fam_code)) return 1;
        Eigen::Map<const Eigen::ArrayXd> yy(Y.data(), Y.size());
        Eigen::Map<const Eigen::ArrayXd> mm(mu.data(), mu.size());
        Eigen::Map<const Eigen::ArrayXd> ww(weights.data(), weights.size());
        double d = fam_code >= 0 ? fglm::dev_resids_sum(fam_code, fam_params, yy, mm, ww)
            : Rcpp::sum(Rcpp::as<Rcpp::NumericVector>(dev_resids_fun(Y, mu, weights)));
        if (fam_code == 10 && prepared_info)
            return fglm::adjusted_dispersion(fam_code,d,weights,rank,&prepared_info->weight_groups);
        if (fam_code >= 10 && fam_code <= 12 && dispersion_weight_groups.empty())
            dispersion_weight_groups = fglm::gamma_weight_groups(weights);
        return fglm::adjusted_dispersion(fam_code, d, weights, rank,
                                         &dispersion_weight_groups);
    }

    // Compute ξ from h, d2mu, var_mu, mu_eta, weights, phi and form z* = z + ξ.
    void apply_firth_xi(const Eigen::Ref<const VectorXd> &h_lev, const Eigen::ArrayXd &d2mu,
                        double phi, VectorXd &zstar)
    {
        zstar = z;
        for (int i = 0; i < nobs; ++i) {
            if (weights[i] > 0 && w[i] != 0 && mu_eta[i] != 0)
                zstar[i] += phi * h_lev[i] * (d2mu[i] / mu_eta[i]) / (2 * w[i] * w[i]);
        }
    }

    // Compute leverages from the current decomposition (dense path).
    void compute_leverages_dense(VectorXd &h_out)
    {
        if(fglm::bounded_firth_predictors(fam_code) &&
            (type==0 || type==1 || type==4 || type==5)) {
            // Form row quadratic forms before applying tiny working weights.
            // Householder Q (or SVD U) has absolute roundoff in saturated rows;
            // dividing that roundoff by a tiny weight corrupts the adjustment.
            MatrixXd basis;
            if(type==5) {
                VectorXd inverse=bSVD.singularValues();
                const double cutoff=inverse.maxCoeff()*threshold();
                for(int j=0;j<inverse.size();++j) inverse[j]=inverse[j]>cutoff ? 1/inverse[j] : 0;
                basis=X*bSVD.matrixV()*inverse.asDiagonal();
            } else {
                MatrixXd R;
                if(type==0) R=PQR.matrixQR().topLeftCorner(rank,rank);
                else if(type==1) R=QR.matrixQR().topLeftCorner(rank,rank);
                else R=FPQR.matrixQR().topLeftCorner(rank,rank);
                MatrixXd design=type==1 ? MatrixXd(X) : MatrixXd(X*Pmat);
                MatrixXd rhs=design.leftCols(rank).transpose();
                basis=R.transpose().triangularView<Lower>().solve(rhs).transpose();
            }
            h_out=(basis.rowwise().squaredNorm().array()*w.array().square()).matrix();
            return;
        }
        if (type == 2) {
            // LLT: h_i = ||L^{-1} (WX_i)'||^2
            MatrixXd V = WX.transpose();
            chol.llt.matrixL().solveInPlace(V);
            h_out = V.colwise().squaredNorm();
        } else if (type == 3) {
            // LDLT: h_i from (LD^{1/2})^{-1}
            MatrixXd inv = chol.ldlt.solve(MatrixXd::Identity(nvars, nvars));
            h_out.resize(nobs);
            for (int i = 0; i < nobs; ++i) {
                auto wx_i = WX.row(i);
                h_out[i] = wx_i * inv * wx_i.transpose();
            }
        } else if (type == 5) {
            // SVD of WX = USV': h_i = ||U_i||^2
            h_out = bSVD.matrixU().rowwise().squaredNorm();
        } else {
            // QR methods (0, 1, 4): h_i from Q.
            // Compute Q explicitly as Q * I_rank (n x rank).
            MatrixXd Q;
            int r = nvars;
            if (type == 0) {
                r = PQR.rank();
                Q = PQR.householderQ() * MatrixXd::Identity(nobs, r);
            } else if (type == 1) {
                Q = QR.householderQ() * MatrixXd::Identity(nobs, r);
            } else { // type == 4
                r = FPQR.rank();
                Q = FPQR.matrixQ() * MatrixXd::Identity(nobs, r);
            }
            h_out = Q.rowwise().squaredNorm();
        }
    }

    // Compute log|X'WX| from the current decomposition.
    void compute_log_det_XtWX()
    {
        double ld = 0.0;
        if (type == 2) {
            const MatrixXd &Lstore = chol.llt.matrixLLT();
            for (int j = 0; j < Lstore.cols(); ++j) ld += std::log(Lstore(j, j));
            log_det_XtWX_ = 2.0 * ld;
        } else if (type == 3) {
            Eigen::VectorXd D = chol.ldlt.vectorD();
            for (int j = 0; j < D.size(); ++j) ld += std::log(std::abs(D[j]));
            log_det_XtWX_ = ld;
        } else if (type == 5) {
            Eigen::ArrayXd s = bSVD.singularValues().array();
            for (int j = 0; j < s.size(); ++j) ld += std::log(s[j]);
            log_det_XtWX_ = 2.0 * ld;
        } else {
            // QR methods: |X'WX| = |R'R| = |R|^2, log|R| = sum(log|R_jj|)
            MatrixXd R;
            if (type == 0)      R = PQR.matrixQR().topRows(nvars);
            else if (type == 1) R = QR.matrixQR().topRows(nvars);
            else                R = FPQR.matrixQR().topRows(nvars);
            for (int j = 0; j < nvars; ++j) ld += std::log(std::abs(R(j, j)));
            log_det_XtWX_ = 2.0 * ld;
        }
    }

    // Update A_prev = (X'WX)^{-1} from current decomposition.
    void update_A_prev()
    {
        MatrixXd I_p = MatrixXd::Identity(nvars, nvars);
        if (type == 2)      A_prev = chol.llt.solve(I_p);
        else if (type == 3) A_prev = chol.ldlt.solve(I_p);
        else if (type == 5) {
            const MatrixXd &V = bSVD.matrixV();
            Eigen::ArrayXd s = bSVD.singularValues().array();
            Eigen::ArrayXd dinv2(s.size());
            for (int j = 0; j < s.size(); ++j) dinv2[j] = 1.0 / (s[j] * s[j]);
            A_prev.noalias() = V * dinv2.matrix().asDiagonal() * V.adjoint();
        } else {
            // QR methods: (X'WX)^{-1} = R^{-1} R'^{-1} (or with permutation)
            if (type == 0) {
                MatrixXd Ri = PQR.matrixQR().topRows(nvars)
                    .triangularView<Upper>().solve(I_p);
                MatrixXd PRi = Pmat * Ri;
                A_prev.noalias() = PRi * PRi.transpose();
            } else if (type == 1) {
                MatrixXd Ri = QR.matrixQR().topRows(nvars)
                    .triangularView<Upper>().solve(I_p);
                A_prev.noalias() = Ri * Ri.transpose();
            } else { // type == 4
                MatrixXd Ri = FPQR.matrixQR().topRows(nvars)
                    .triangularView<Upper>().solve(I_p);
                MatrixXd PRi = Pmat * Ri;
                A_prev.noalias() = PRi * PRi.transpose();
            }
        }
        A_prev_available = true;
    }

    void solve_wls_firth()
    {
        beta_prev = beta;

        double phi = compute_firth_phi();
        gamma_step_phi = phi;
        if (fam_code == fglm::FAM_GAMMA_LOG && prepared_info && gamma_adjustment.size() == 0)
            gamma_adjustment = prepared_info->adjustment;

        if (prepared_info && (fam_code == 0 || fam_code == 10)) {
            chol.rhs.noalias() = X.adjoint() * (w.array().square() * z.array()).matrix();
            if (fam_code == 10) chol.rhs.noalias() += phi * prepared_info->adjustment;
            beta = prepared_info->solve(chol.rhs);
            log_det_XtWX_ = prepared_info->logdet;
            return;
        }
        Eigen::ArrayXd d2mu(nobs);
        compute_d2mu(d2mu);

        if (prepared_info) {
            VectorXd zstar;
            apply_firth_xi(prepared_info->leverage, d2mu, phi, zstar);
            chol.rhs.noalias() = X.adjoint() *
                (w.array().square() * zstar.array()).matrix();
            beta = prepared_info->solve(chol.rhs);
            log_det_XtWX_ = prepared_info->logdet;
            return;
        }

        // --- Streaming path (big.matrix + Cholesky) ---
        if (use_streaming) {
            const bool current_information=fglm::bounded_firth_predictors(fam_code);
            if ((fam_code == fglm::FAM_GAMMA_LOG && !A_prev_available) || current_information) {
                fglm::accumulate_xtwx_streamed(X, w, chol.gram, -1, &block_pool);
                chol.factorize(type);
                compute_log_det_XtWX(); update_A_prev(); factor_ready = true;
            }
            const bool reuse_factor = (constant_weights || current_information) && factor_ready;
            if (!A_prev_available || fam_code == fglm::FAM_GAUSSIAN_IDENTITY) {
                if (!reuse_factor) fglm::accumulate_xtwx_streamed(X, w, chol.gram, -1, &block_pool);
                fglm::accumulate_xtwz_streamed(X, w, z, chol.rhs, -1, &block_pool);
            } else {
                fglm::accumulate_firth_streamed(
                    X, w, z, Eigen::Map<const Eigen::VectorXd>(d2mu.data(), nobs),
                    var_mu, mu_eta, weights, phi, A_prev, chol.gram, chol.rhs,
                    -1, !reuse_factor,
                    fam_code == fglm::FAM_GAMMA_LOG ? &streaming_gamma_adjustment : nullptr,
                    current_information ? &binomial_working.score : nullptr,
                    current_information ? &binomial_working.ratio : nullptr, &block_pool);
            }
            if (!reuse_factor) chol.factorize_and_solve(type, rank, beta);
            else if (type == 2) beta = chol.llt.solve(chol.rhs);
            else beta = chol.ldlt.solve(chol.rhs);
            if (!reuse_factor) {
                compute_log_det_XtWX();
                update_A_prev();
            }
            factor_ready = true;
            rank = nvars;
            if (fam_code == fglm::FAM_GAMMA_LOG && streaming_gamma_adjustment.size() == nvars)
                gamma_adjustment = streaming_gamma_adjustment;
            return;
        }

        // --- Dense path: exact leverages from current decomposition ---
        bool reuse_factor = constant_weights && factor_ready;
        if (!reuse_factor) {
            form_WX();

            // Decompose
            if (type == 0) {
                PQR.compute(WX);
                Pmat = PQR.colsPermutation();
                rank = PQR.rank();
            } else if (type == 1) {
                QR.compute(WX);
                if ((QR.matrixQR().topLeftCorner(nvars, nvars).diagonal().array().abs() <=
                     WX.norm() * threshold()).any())
                    Rcpp::stop("Unpivoted QR requires full rank; use method = 'qr'.");
                rank = nvars;
            } else if (type == 2 || type == 3) {
                update_XtWX();
                chol.factorize(type);
                rank = nvars;
            } else if (type == 4) {
                FPQR.compute(WX);
                Pmat = FPQR.colsPermutation();
                rank = FPQR.rank();
            } else if (type == 5) {
                compute_thin_svd(bSVD, WX);
                rank = bSVD.rank();
            }
            factor_ready = true;
        }

        // Compute leverages and Firth adjustment
        VectorXd h_lev;
        if (reuse_factor) h_lev = constant_leverages;
        else {
            compute_leverages_dense(h_lev);
            if (constant_weights) constant_leverages = h_lev;
        }

        if (fam_code == fglm::FAM_GAMMA_LOG && gamma_adjustment.size() == 0)
            gamma_adjustment.noalias() = 0.5 * X.adjoint() * h_lev;
        VectorXd zstar;
        if(fglm::bounded_firth_predictors(fam_code)) {
            // Form the weighted response directly. In an underflowed tail,
            // zero information contributes exactly zero, not QR roundoff * exp(eta).
            for(int i=0;i<nobs;++i) {
                if(w[i]>0) wz[i]=w[i]*z[i]+(binomial_working.score[i]+
                    .5*h_lev[i]*binomial_working.ratio[i])/w[i];
                else {
                    if(binomial_working.score[i]!=0)
                        Rcpp::stop("binomial working information underflow; use less extreme starting coefficients");
                    wz[i]=0;
                }
            }
        } else {
            apply_firth_xi(h_lev, d2mu, phi, zstar);
            wz.noalias() = w.cwiseProduct(zstar);
        }
        if (type == 0) {
            if (rank == nvars) {
                beta = PQR.solve(wz);
            } else {
                effects = PQR.householderQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank) = PQR.matrixQR().topLeftCorner(rank, rank)
                    .triangularView<Upper>().solve(effects.head(rank));
                beta = Pmat * beta;
            }
        } else if (type == 1) {
            beta = QR.solve(wz);
        } else if (type == 2) {
            beta = chol.llt.solve(WX_adjoint_times(wz));
        } else if (type == 3) {
            beta = chol.ldlt.solve(WX_adjoint_times(wz));
        } else if (type == 4) {
            if (rank == nvars) {
                beta = FPQR.solve(wz);
            } else {
                effects = FPQR.matrixQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank) = FPQR.matrixQR().topLeftCorner(rank, rank)
                    .triangularView<Upper>().solve(effects.head(rank));
                beta = Pmat * beta;
            }
        } else if (type == 5) {
            beta = bSVD.solve(wz);
        }

        compute_log_det_XtWX();
    }

    // much of solve_wls() comes directly
    // from the source code of the RcppEigen package
    virtual void solve_wls(int iter) override
    {
        if (firth_) { solve_wls_firth(); return; }
        //enum {ColPivQR_t = 0, QR_t, LLT_t, LDLT_t, SVD_t, SymmEigen_t, GESDD_t};

        beta_prev = beta;

        if (constant_weights && factor_ready && (type == 2 || type == 3)) {
            VectorXd rhs;
            fglm::accumulate_xtwz_streamed(X, w, z, rhs, -1, &block_pool);
            if (type == 2) beta = chol.llt.solve(rhs);
            else beta = chol.ldlt.solve(rhs);
            return;
        }
        factor_ready = true;

        // Cholesky methods (2 or 3), dense or big.matrix: never materialize
        // the n*p product W*X. Instead accumulate X'W^2 X and X'W^2 z
        // directly in row blocks (threaded, identical for every thread count).
        if (use_streaming) {
            fglm::accumulate_xtwx_xtwz_fused(X, w, z, chol.gram, chol.rhs,
                                               block_buf, wz_block_buf, -1, &block_pool);
            chol.factorize_and_solve(type, rank, beta);
            return;
        }

        // Pre-multiply once per iteration into pre-allocated buffers,
        // then feed them to every decomposition.  Both buffers are sized in
        // the constructor.
        form_WX();
        wz.noalias() = w.cwiseProduct(z);

        if (type == 0)
        {
            PQR.compute(WX); // decompose the model matrix
            Pmat = (PQR.colsPermutation());
            rank                               = PQR.rank();
            if (rank == nvars)
            {	// full rank case
                beta     = PQR.solve(wz);
            } else
            {
                Rinv = (PQR.matrixQR().topLeftCorner(rank, rank).
                                                      triangularView<Upper>().
                                                      solve(MatrixXd::Identity(rank, rank)));
                effects = PQR.householderQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank)                 = Rinv * effects.head(rank);
                beta                            = Pmat * beta;

                // create fitted values from effects
                // (can't use X*m_coef if X is rank-deficient)
                effects.tail(nobs - rank).setZero();
            }
        } else if (type == 1)
        {
            QR.compute(WX);
            if ((QR.matrixQR().topLeftCorner(nvars, nvars).diagonal().array().abs() <=
                 WX.norm() * threshold()).any())
                Rcpp::stop("Unpivoted QR requires full rank; use method = 'qr'.");
            beta                     = QR.solve(wz);
        } else if (type == 2 || type == 3) {
            update_XtWX();
            chol.rhs = WX_adjoint_times(wz);
            chol.factorize_and_solve(type, rank, beta);
        } else if (type == 4)
        {
            FPQR.compute(WX); // decompose the model matrix
            Pmat = (FPQR.colsPermutation());
            rank                               = FPQR.rank();
            if (rank == nvars)
            {	// full rank case
                beta     = FPQR.solve(wz);
            } else
            {
                Rinv = (FPQR.matrixQR().topLeftCorner(rank, rank).
                            triangularView<Upper>().
                            solve(MatrixXd::Identity(rank, rank)));
                effects = FPQR.matrixQ().adjoint() * wz;
                beta.setZero();
                beta.head(rank)                 = Rinv * effects.head(rank);
                beta                            = Pmat * beta;

                effects.tail(nobs - rank).setZero();
            }
        } else if (type == 5)
        {
            compute_thin_svd(bSVD, WX);
            rank                               = bSVD.rank();
            beta                               = bSVD.solve(wz);
            //FIXME: Check on the permutation in the LDLT and incorporate it in
            //the coefficients and the standard error computation.
        }
        // } else if (type == 4)
        // {
        // //     UDV.compute((w.asDiagonal() * X).jacobiSvd(ComputeThinU|ComputeThinV));
        // //     MatrixXd             VDi(UDV.matrixV() *
        // //         Dplus(UDV.singularValues().array()).matrix().asDiagonal());
        // //     beta                   = VDi * UDV.matrixU().adjoint() * (z.array() * w.array()).matrix();
        // //     //m_fitted                 = X * m_coef;
        // //     //m_se                     = VDi.rowwise().norm();
        // // } else if (type == 5)
        // // {
        //     eig.compute(XtWX().selfadjointView<Lower>());
        //     MatrixXd   VDi(eig.eigenvectors() *
        //         Dplus(eig.eigenvalues().array()).sqrt().matrix().asDiagonal());
        //     beta         = VDi * VDi.adjoint() * X.adjoint() * (z.array() * w.array()).matrix();
        //     //m_fitted       = X * m_coef;
        //     //m_se           = VDi.rowwise().norm();
        // }
        
    }
    
    void finalize_inference(int iter) override
    {
        if (prepared_info) {
            update_var_mu(); update_mu_eta(); update_w();
            if (prepared_info) {
                save_vcov();
                return;
            }
        }
        if (type != 2 && type != 3) {
            GlmBase<Eigen::VectorXd, Eigen::MatrixXd>::finalize_inference(iter);
            return;
        }

        // Cholesky requires full rank, so inference needs only the information
        // at the reported mean. A working response, coefficient solve, and
        // Firth leverage adjustment would be discarded at this point.
        update_var_mu();
        update_mu_eta();
        update_w();
        if (!(constant_weights && factor_ready)) {
            if (use_streaming) fglm::accumulate_xtwx_streamed(X, w, chol.gram, -1, &block_pool);
            else {
                form_WX();
                update_XtWX();
            }
            chol.factorize(type);
        }
        if (firth_) {
            double previous_log_det = log_det_XtWX_;
            compute_log_det_XtWX();
            dev += previous_log_det - log_det_XtWX_;
        }
        save_vcov();
    }

    virtual void save_vcov() override
    {
        if (prepared_info) {
            vcov = prepared_info->covariance;
            return;
        }
        if (type == 2 || type == 3) {
            chol.covariance(type, vcov);
            return;
        }
        const double NaN = std::numeric_limits<double>::quiet_NaN();
        MatrixXd I_p = MatrixXd::Identity(nvars, nvars);

        if (type == 0)
        {
            if (rank == nvars)
            {
                MatrixXd RfullInv = PQR.matrixQR().topRows(nvars).
                    triangularView<Upper>().solve(I_p);
                MatrixXd PRinv = Pmat * RfullInv;
                vcov.noalias() = PRinv * PRinv.transpose();
            } else
            {
                Rinv = PQR.matrixQR().topLeftCorner(rank, rank).triangularView<Upper>().solve(MatrixXd::Identity(rank, rank));
                MatrixXd cov_red = Rinv * Rinv.transpose();
                MatrixXd cov_padded = MatrixXd::Zero(nvars, nvars);
                cov_padded.topLeftCorner(rank, rank) = cov_red;
                vcov.noalias() = Pmat * cov_padded * Pmat.transpose();
                for (int j = rank; j < nvars; ++j)
                {
                    int aliased = Pmat.indices()[j];
                    vcov.row(aliased).setConstant(NaN);
                    vcov.col(aliased).setConstant(NaN);
                }
            }
        } else if (type == 1)
        {
            MatrixXd RfullInv = QR.matrixQR().topRows(nvars).
                triangularView<Upper>().solve(I_p);
            vcov.noalias() = RfullInv * RfullInv.transpose();
        } else if (type == 4)
        {
            if (rank == nvars)
            {
                MatrixXd RfullInv = FPQR.matrixQR().topRows(nvars).
                    triangularView<Upper>().solve(I_p);
                MatrixXd PRinv = Pmat * RfullInv;
                vcov.noalias() = PRinv * PRinv.transpose();
            } else
            {
                Rinv = FPQR.matrixQR().topLeftCorner(rank, rank).triangularView<Upper>().solve(MatrixXd::Identity(rank, rank));
                MatrixXd cov_red = Rinv * Rinv.transpose();
                MatrixXd cov_padded = MatrixXd::Zero(nvars, nvars);
                cov_padded.topLeftCorner(rank, rank) = cov_red;
                vcov.noalias() = Pmat * cov_padded * Pmat.transpose();
                for (int j = rank; j < nvars; ++j)
                {
                    int aliased = Pmat.indices()[j];
                    vcov.row(aliased).setConstant(NaN);
                    vcov.col(aliased).setConstant(NaN);
                }
            }
        } else if (type == 5)
        {
            // (X' W^2 X)^{-1} = V D^{-2} V'  where WX = U D V'
            const MatrixXd &V = bSVD.matrixV();
            ArrayXd s = bSVD.singularValues().array();
            ArrayXd dinv2 = ArrayXd::Zero(s.size());
            double comp = (s.size() > 0 ? s.maxCoeff() : 0.0) * threshold();
            for (int j = 0; j < s.size(); ++j) dinv2[j] = (s[j] < comp) ? 0.0 : 1.0/(s[j]*s[j]);
            vcov.noalias() = V * dinv2.matrix().asDiagonal() * V.adjoint();
        }
    }

    virtual void save_se() override
    {

        if (type == 0)
        {
            if (rank == nvars) 
            {	// full rank case
                se       = Pmat * PQR.matrixQR().topRows(nvars).
                    triangularView<Upper>().solve(MatrixXd::Identity(nvars, nvars)).rowwise().norm();
                return;
            } else 
            {
                // create fitted values from effects
                // (can't use X*m_coef if X is rank-deficient)
                se.head(rank)                    = Rinv.rowwise().norm();
                se                               = Pmat * se;
                for (int j = rank; j < nvars; ++j) {
                    int aliased_idx = Pmat.indices()[j];
                    se[aliased_idx] = std::numeric_limits<double>::quiet_NaN();
                }
            }
        } else if (type == 1)
        {
            se                       = QR.matrixQR().topRows(nvars).
                triangularView<Upper>().solve(MatrixXd::Identity(nvars, nvars)).rowwise().norm();
        } else if (type == 2)
        {
            se              = chol.llt.matrixL().solve(MatrixXd::Identity(nvars, nvars)).colwise().norm();
        } else if (type == 3)
        {
            se              = chol.ldlt.solve(MatrixXd::Identity(nvars, nvars)).diagonal().array().sqrt();
        } else if (type == 4)
        {
            if (rank == nvars) 
            {	// full rank case
                se       = Pmat * FPQR.matrixQR().topRows(nvars).
                triangularView<Upper>().solve(MatrixXd::Identity(nvars, nvars)).rowwise().norm();
                return;
            } else 
            {
                // create fitted values from effects
                // (can't use X*m_coef if X is rank-deficient)
                se.head(rank)                    = Rinv.rowwise().norm();
                se                               = Pmat * se;
                for (int j = rank; j < nvars; ++j) {
                    int aliased_idx = Pmat.indices()[j];
                    se[aliased_idx] = std::numeric_limits<double>::quiet_NaN();
                }
            }
        } else if (type == 5)
        {
            // SE_i = sqrt((X' W^2 X)^{-1}_{ii}) = ||V_i row||_{D^{-1}}
            const MatrixXd &V = bSVD.matrixV();
            ArrayXd s = bSVD.singularValues().array();
            ArrayXd dinv = ArrayXd::Zero(s.size());
            double comp = (s.size() > 0 ? s.maxCoeff() : 0.0) * threshold();
            for (int j = 0; j < s.size(); ++j) dinv[j] = (s[j] < comp) ? 0.0 : 1.0/s[j];
            MatrixXd VDinv = V * dinv.matrix().asDiagonal();
            se = VDinv.rowwise().norm();
        }

    }
    

public:
    glm(const Eigen::Ref<const MatrixXd> &X_,
        const Map<VectorXd> &Y_,
        const Map<VectorXd> &weights_,
        const Map<VectorXd> &offset_,
        Function &variance_fun_,
        Function &mu_eta_fun_,
        Function &linkinv_,
        Function &dev_resids_fun_,
        Function &valideta_,
        Function &validmu_,
        double tol_ = 1e-6,
        int maxit_ = 100,
        int type_ = 1,
        bool is_big_matrix_ = false,
        int fam_code_ = -1,
        const fglm::FamilyParams &fam_params_ = fglm::FamilyParams(),
        bool firth_flag = false,
        const PreparedGlmInfo* prepared_ = nullptr) :
        GlmMatrix(X_, firth_flag, Y_, weights_, offset_, variance_fun_, mu_eta_fun_,
                  linkinv_, dev_resids_fun_, valideta_, validmu_, tol_, maxit_,
                  type_, fam_code_, fam_params_),
        chol(X_.cols()),
        WX((prepared_ || blocked_normal_equations(type_, is_big_matrix_, firth_flag)) ? 0 : X_.rows(),
           (prepared_ || blocked_normal_equations(type_, is_big_matrix_, firth_flag)) ? 0 : X_.cols()),
        wz(blocked_normal_equations(type_, is_big_matrix_, firth_flag) ? 0 : X_.rows()),
        use_streaming(blocked_normal_equations(type_, is_big_matrix_, firth_flag)),
        prepared_info(prepared_)
    {}

    // Fisher decrement sum_i (w_i x_i' delta)^2 of the IRLS update the
    // solver would take next from the current beta (including the boundary
    // step), without taking it. At an interior point this equals g' I^{-1} g;
    // at a boundary optimum, where the score is not zero, it is the
    // decrement of the constrained step and tends to zero. Requires eta and
    // mu at the current beta; beta and eta are restored.
    double trial_decrement()
    {
        const VectorXd b0 = beta, e0 = eta;
        update_var_mu(); update_mu_eta(); update_z(); update_w();
        solve_wls(1);
        apply_boundary_step(1);
        double lam = std::numeric_limits<double>::infinity();
        if (beta.allFinite()) {
            const VectorXd d = X * (beta - b0);
            lam = (w.array() * d.array()).square().sum();
        }
        beta = b0; beta_prev = b0; eta = e0; boundary_held = 0;
        return lam;
    }

    virtual VectorXd get_beta() override
    {
        VectorXd out = beta;
        if (type == 0 || type == 4) {
            for (int j = rank; j < nvars; ++j)
                out[Pmat.indices()[j]] = NA_REAL;
        }
        return out;
    }

    // Allow the NB / hurdle / ZI drivers to update theta (and other
    // params-aware fields) between successive IRLS passes, without
    // reconstructing the solver.
    void set_fam_params(const fglm::FamilyParams &p) { fam_params = p; }

    void append_bias_diagnostics(Rcpp::List& out, double phi, bool inference)
    {
        const std::string reason = firth_step_failed ? "nonfinite_scoring_step" : gamma_step_failed ? "step_halving_failed" :
            (conv ? "converged" : "iteration_limit");
        out["convergence.reason"] = reason;
        if(fglm::bounded_firth_predictors(fam_code)) {
            out["step.reductions"]=firth_step_reductions;out["stable.binomial"]=true;
        }
        if (!inference && !constant_weights) return;
        VectorXd score;
        if (fam_code == fglm::FAM_GAMMA_LOG && gamma_adjustment.size() == nvars) {
            score = X.adjoint()*(weights.array()*(Y.array()/mu.array()-1)/phi).matrix() + gamma_adjustment;
        } else if (fam_code == fglm::FAM_GAUSSIAN_IDENTITY) {
            score = X.adjoint()*(weights.array()*(Y.array()-mu.array())/phi).matrix();
        } else {
            if (!inference) { update_var_mu(); update_mu_eta(); update_w(); }
            VectorXd h;
            if (prepared_info) h = prepared_info->leverage;
            else if (constant_leverages.size() == nobs) h = constant_leverages;
            else if (use_streaming) {
                update_A_prev();
                h.resize(nobs);
                const int block = fglm::default_chunk_rows();
                for (int r=0;r<nobs;r+=block) {
                    int k=std::min(block,nobs-r);
                    MatrixXd xa = X.middleRows(r,k)*A_prev;
                    h.segment(r,k) = ((xa.array()*X.middleRows(r,k).array()).rowwise().sum()*
                        w.segment(r,k).array().square()).matrix();
                }
            } else compute_leverages_dense(h);
            ArrayXd d2mu(nobs); compute_d2mu(d2mu);
            VectorXd contribution = VectorXd::Zero(nobs);
            if(fglm::bounded_firth_predictors(fam_code)) {
                contribution=binomial_working.score;
                for(int i=0;i<nobs;++i) if(binomial_working.weight[i]>0)
                    contribution[i]+=.5*h[i]*binomial_working.ratio[i];
            } else for (int i=0;i<nobs;++i) if (weights[i] > 0 && mu_eta[i] != 0)
                contribution[i] = weights[i]*mu_eta[i]*(Y[i]-mu[i])/(phi*var_mu[i]) +
                    h[i]*d2mu[i]/(2*mu_eta[i]);
            score = X.adjoint()*contribution;
        }
        VectorXd information = information_diagonal()/phi;
        const double dev = Rcpp::as<double>(out["deviance"]);
        fglm::GammaDispersionTerms terms;
        if (fam_code >= 10 && fam_code <= 12) {
            if (dispersion_weight_groups.empty()) dispersion_weight_groups = fglm::gamma_weight_groups(weights);
            terms.add(dispersion_weight_groups,phi);
        }
        double ds, ds_scaled;
        fglm::dispersion_diagnostics(fam_code,dev,(weights.array()>0).count(),rank,phi,terms,ds,ds_scaled);
        fglm::append_adjusted_diagnostics(out,score,information,ds,ds_scaled,reason);
    }
    bool   get_firth()        const { return firth_; }

};

#endif // GLM_H
