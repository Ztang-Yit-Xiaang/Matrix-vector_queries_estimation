import RandNLA.MatrixConfidence

set_option pp.universes true
set_option pp.explicit true
set_option pp.fullNames true

#check @RandNLA.OriginalComparison
#print axioms RandNLA.OriginalComparison
#check @RandNLA.OriginalComparison.mk
#check @RandNLA.OriginalComparison.checkingQueries
#print axioms RandNLA.OriginalComparison.checkingQueries
#check @RandNLA.OriginalComparison.originalProbes
#print axioms RandNLA.OriginalComparison.originalProbes
#check @RandNLA.OriginalComparison.candidateProbes
#print axioms RandNLA.OriginalComparison.candidateProbes
#check @RandNLA.OriginalComparison.checkingQueries_even
#print axioms RandNLA.OriginalComparison.checkingQueries_even
#check @RandNLA.OriginalComparison.checkingQueries_at_least_two
#print axioms RandNLA.OriginalComparison.checkingQueries_at_least_two
#check @RandNLA.OriginalComparison.originalProbes_pos
#print axioms RandNLA.OriginalComparison.originalProbes_pos
#check @RandNLA.OriginalComparison.original_ledger
#print axioms RandNLA.OriginalComparison.original_ledger
#check @RandNLA.OriginalComparison.candidateProbes_pos
#print axioms RandNLA.OriginalComparison.candidateProbes_pos
#check @RandNLA.OriginalComparison.candidate_ledger
#print axioms RandNLA.OriginalComparison.candidate_ledger
#check @RandNLA.OriginalComparison.candidateProbes_lt_original
#print axioms RandNLA.OriginalComparison.candidateProbes_lt_original
#check @RandNLA.OriginalComparison.delta
#print axioms RandNLA.OriginalComparison.delta
#check @RandNLA.PaidComparison
#print axioms RandNLA.PaidComparison
#check @RandNLA.PaidComparison.mk
#check @RandNLA.PaidComparison.checkingQueries
#print axioms RandNLA.PaidComparison.checkingQueries
#check @RandNLA.PaidComparison.finalProbes
#print axioms RandNLA.PaidComparison.finalProbes
#check @RandNLA.PaidComparison.checkingQueries_even
#print axioms RandNLA.PaidComparison.checkingQueries_even
#check @RandNLA.PaidComparison.checkingQueries_at_least_two
#print axioms RandNLA.PaidComparison.checkingQueries_at_least_two
#check @RandNLA.PaidComparison.finalProbes_pos
#print axioms RandNLA.PaidComparison.finalProbes_pos
#check @RandNLA.PaidComparison.ledger
#print axioms RandNLA.PaidComparison.ledger
#check @RandNLA.PaidComparison.delta
#print axioms RandNLA.PaidComparison.delta
#check @RandNLA.OriginalComparison.asPaid
#print axioms RandNLA.OriginalComparison.asPaid
#check @RandNLA.original_and_paid_count
#print axioms RandNLA.original_and_paid_count
#check @RandNLA.original_minus_paid_delta
#print axioms RandNLA.original_minus_paid_delta
#check @RandNLA.accept_and_harm_of_coverage
#print axioms RandNLA.accept_and_harm_of_coverage
#check @RandNLA.residualProjector
#print axioms RandNLA.residualProjector
#check @RandNLA.frobeniusSq
#print axioms RandNLA.frobeniusSq
#check @RandNLA.frobeniusSq_nonneg
#print axioms RandNLA.frobeniusSq_nonneg
#check @RandNLA.frobeniusSq_transpose
#print axioms RandNLA.frobeniusSq_transpose
#check @RandNLA.trace_transpose_mul_eq_frobeniusSq
#print axioms RandNLA.trace_transpose_mul_eq_frobeniusSq
#check @RandNLA.offDiagonalSq
#print axioms RandNLA.offDiagonalSq
#check @RandNLA.offDiagonalSq_nonneg
#print axioms RandNLA.offDiagonalSq_nonneg
#check @RandNLA.offDiagonalSq_le_frobeniusSq
#print axioms RandNLA.offDiagonalSq_le_frobeniusSq
#check @RandNLA.offDiagonal_sum_le_frobeniusSq
#print axioms RandNLA.offDiagonal_sum_le_frobeniusSq
#check @RandNLA.frobeniusSq_projection_pythagoras
#print axioms RandNLA.frobeniusSq_projection_pythagoras
#check @RandNLA.frobeniusSq_left_projection_le
#print axioms RandNLA.frobeniusSq_left_projection_le
#check @RandNLA.frobeniusSq_right_projection_le
#print axioms RandNLA.frobeniusSq_right_projection_le
#check @RandNLA.frobeniusSq_sandwich_projection_le
#print axioms RandNLA.frobeniusSq_sandwich_projection_le
#check @RandNLA.nested_projectors_reverse
#print axioms RandNLA.nested_projectors_reverse
#check @RandNLA.nested_residual_sandwich
#print axioms RandNLA.nested_residual_sandwich
#check @RandNLA.nested_residual_frobeniusSq_le
#print axioms RandNLA.nested_residual_frobeniusSq_le
#check @RandNLA.nested_residual_known_norm_bound
#print axioms RandNLA.nested_residual_known_norm_bound
#check @RandNLA.basis_residual_symmetric
#print axioms RandNLA.basis_residual_symmetric
#check @RandNLA.basis_residual_idempotent
#print axioms RandNLA.basis_residual_idempotent
#check @RandNLA.residual_symmetric
#print axioms RandNLA.residual_symmetric
#check @RandNLA.frobeniusNorm
#print axioms RandNLA.frobeniusNorm
#check @RandNLA.frobeniusNorm_sq
#print axioms RandNLA.frobeniusNorm_sq
#check @RandNLA.frobeniusNorm_le_iff
#print axioms RandNLA.frobeniusNorm_le_iff
#check @RandNLA.frobeniusNorm_sandwich_projection_le
#print axioms RandNLA.frobeniusNorm_sandwich_projection_le
#check @RandNLA.nested_residual_frobeniusNorm_le
#print axioms RandNLA.nested_residual_frobeniusNorm_le
#check @RandNLA.RademacherModel.SignCube
#print axioms RandNLA.RademacherModel.SignCube
#check @RandNLA.RademacherModel.sign
#print axioms RandNLA.RademacherModel.sign
#check @RandNLA.RademacherModel.signLaw
#print axioms RandNLA.RademacherModel.signLaw
#check @RandNLA.RademacherModel.cubeLaw
#print axioms RandNLA.RademacherModel.cubeLaw
#check @RandNLA.RademacherModel.sign_sq
#print axioms RandNLA.RademacherModel.sign_sq
#check @RandNLA.RademacherModel.sign_mean
#print axioms RandNLA.RademacherModel.sign_mean
#check @RandNLA.RademacherModel.sign_power_mean
#print axioms RandNLA.RademacherModel.sign_power_mean
#check @RandNLA.RademacherModel.independent_signs
#print axioms RandNLA.RademacherModel.independent_signs
#check @RandNLA.RademacherModel.integrable_cube
#print axioms RandNLA.RademacherModel.integrable_cube
#check @RandNLA.RademacherModel.monomial_mean
#print axioms RandNLA.RademacherModel.monomial_mean
#check @RandNLA.RademacherModel.sign_product_mean
#print axioms RandNLA.RademacherModel.sign_product_mean
#check @RandNLA.RademacherModel.four_sign_mean
#print axioms RandNLA.RademacherModel.four_sign_mean
#check @RandNLA.RademacherModel.quadraticForm
#print axioms RandNLA.RademacherModel.quadraticForm
#check @RandNLA.RademacherModel.quadraticForm_mean
#print axioms RandNLA.RademacherModel.quadraticForm_mean
#check @RandNLA.RademacherModel.offEntry
#print axioms RandNLA.RademacherModel.offEntry
#check @RandNLA.RademacherModel.centeredForm
#print axioms RandNLA.RademacherModel.centeredForm
#check @RandNLA.RademacherModel.centeredForm_eq
#print axioms RandNLA.RademacherModel.centeredForm_eq
#check @RandNLA.RademacherModel.centeredForm_second_moment
#print axioms RandNLA.RademacherModel.centeredForm_second_moment
#check @RandNLA.RademacherModel.quadraticForm_variance
#print axioms RandNLA.RademacherModel.quadraticForm_variance
#check @RandNLA.RademacherModel.fourth_central_moment_eq_zero_of_variance_eq_zero
#print axioms RandNLA.RademacherModel.fourth_central_moment_eq_zero_of_variance_eq_zero
#check @RandNLA.pairStatistic
#print axioms RandNLA.pairStatistic
#check @RandNLA.fourthCentralMoment
#print axioms RandNLA.fourthCentralMoment
#check @RandNLA.pairStatistic_mean
#print axioms RandNLA.pairStatistic_mean
#check @RandNLA.pairStatistic_variance
#print axioms RandNLA.pairStatistic_variance
#check @RandNLA.fourthCentralMoment_eq_zero_of_variance_eq_zero
#print axioms RandNLA.fourthCentralMoment_eq_zero_of_variance_eq_zero
#check @RandNLA.pairStatistic_ae_zero_of_variance_eq_zero
#print axioms RandNLA.pairStatistic_ae_zero_of_variance_eq_zero
#check @RandNLA.pairStatistic_variance_le_eight
#print axioms RandNLA.pairStatistic_variance_le_eight
#check @RandNLA.variance_sub_le_eight_of_bounds
#print axioms RandNLA.variance_sub_le_eight_of_bounds
#check @RandNLA.pairContrast
#print axioms RandNLA.pairContrast
#check @RandNLA.pairContrast_mean
#print axioms RandNLA.pairContrast_mean
#check @RandNLA.pairContrast_variance_le
#print axioms RandNLA.pairContrast_variance_le
#check @RandNLA.pairContrast_variance_le_norm
#print axioms RandNLA.pairContrast_variance_le_norm
#check @RandNLA.pairBatchMean
#print axioms RandNLA.pairBatchMean
#check @RandNLA.pairBatchMean_mean
#print axioms RandNLA.pairBatchMean_mean
#check @RandNLA.pairBatchMean_variance
#print axioms RandNLA.pairBatchMean_variance
#check @RandNLA.pairBatchMean_independent_coordinates
#print axioms RandNLA.pairBatchMean_independent_coordinates
#check @RandNLA.pairContrastBatch_variance_envelope
#print axioms RandNLA.pairContrastBatch_variance_envelope
#check @RandNLA.pairContrastBatch_mean
#print axioms RandNLA.pairContrastBatch_mean
#check @RandNLA.pairContrastBatch_confidence
#print axioms RandNLA.pairContrastBatch_confidence
#check @RandNLA.finalProbeLaw
#print axioms RandNLA.finalProbeLaw
#check @RandNLA.frozenTraceEstimator
#print axioms RandNLA.frozenTraceEstimator
#check @RandNLA.frozenTraceEstimator_mean
#print axioms RandNLA.frozenTraceEstimator_mean
#check @RandNLA.frozenTraceEstimator_variance
#print axioms RandNLA.frozenTraceEstimator_variance
#check @RandNLA.frozenTraceEstimator_mse
#print axioms RandNLA.frozenTraceEstimator_mse
#check @RandNLA.RademacherModel.incidenceCount
#print axioms RandNLA.RademacherModel.incidenceCount
#check @RandNLA.RademacherModel.sign_product_eq_incidence_monomial
#print axioms RandNLA.RademacherModel.sign_product_eq_incidence_monomial
#check @RandNLA.RademacherModel.indexed_sign_product_mean
#print axioms RandNLA.RademacherModel.indexed_sign_product_mean
#check @RandNLA.RademacherModel.FourEdges
#print axioms RandNLA.RademacherModel.FourEdges
#check @RandNLA.RademacherModel.edgeEndpoint
#print axioms RandNLA.RademacherModel.edgeEndpoint
#check @RandNLA.RademacherModel.evenEdgeIncidence
#print axioms RandNLA.RademacherModel.evenEdgeIncidence
#check @RandNLA.RademacherModel.edge_sign_product_eq
#print axioms RandNLA.RademacherModel.edge_sign_product_eq
#check @RandNLA.RademacherModel.edge_sign_product_mean
#print axioms RandNLA.RademacherModel.edge_sign_product_mean
#check @RandNLA.RademacherModel.evenEdgeFourthSum
#print axioms RandNLA.RademacherModel.evenEdgeFourthSum
#check @RandNLA.RademacherModel.quadraticForm_fourth_power_expansion
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_power_expansion
#check @RandNLA.RademacherModel.quadraticForm_fourth_moment_eq_evenEdgeSum
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_moment_eq_evenEdgeSum
#check @RandNLA.RademacherModel.zeroDiagonal
#print axioms RandNLA.RademacherModel.zeroDiagonal
#check @RandNLA.RademacherModel.quadraticForm_zeroDiagonal_eq_centered
#print axioms RandNLA.RademacherModel.quadraticForm_zeroDiagonal_eq_centered
#check @RandNLA.RademacherModel.quadraticForm_fourth_central_moment_eq_evenEdgeSum
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_central_moment_eq_evenEdgeSum
#check @RandNLA.frobeniusSq_mul_le
#print axioms RandNLA.frobeniusSq_mul_le
#check @RandNLA.three_matching_square_le
#print axioms RandNLA.three_matching_square_le
#check @RandNLA.distinctMatchingSq
#print axioms RandNLA.distinctMatchingSq
#check @RandNLA.distinctMatchingSq_le_nine
#print axioms RandNLA.distinctMatchingSq_le_nine
#check @RandNLA.walshFourthExpression
#print axioms RandNLA.walshFourthExpression
#check @RandNLA.walshFourthExpression_le_fifteen
#print axioms RandNLA.walshFourthExpression_le_fifteen
#check @RandNLA.RademacherModel.zeroDiagonal_symmetric
#print axioms RandNLA.RademacherModel.zeroDiagonal_symmetric
#check @RandNLA.RademacherModel.zeroDiagonal_diag
#print axioms RandNLA.RademacherModel.zeroDiagonal_diag
#check @RandNLA.RademacherModel.zeroDiagonal_frobeniusSq
#print axioms RandNLA.RademacherModel.zeroDiagonal_frobeniusSq
#check @RandNLA.RademacherModel.quadraticForm_fourth_central_moment_le_fifteen_of_walsh_identity
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_central_moment_le_fifteen_of_walsh_identity
#check @RandNLA.RademacherModel.MatrixFourthWalshIdentity
#print axioms RandNLA.RademacherModel.MatrixFourthWalshIdentity
#check @RandNLA.RademacherModel.quadraticForm_fourth_central_moment_le_fifteen_of_coefficient_identity
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_central_moment_le_fifteen_of_coefficient_identity
#check @RandNLA.RademacherModel.walshCharacter
#print axioms RandNLA.RademacherModel.walshCharacter
#check @RandNLA.RademacherModel.walshCharacter_eq_product
#print axioms RandNLA.RademacherModel.walshCharacter_eq_product
#check @RandNLA.RademacherModel.walshCharacter_empty
#print axioms RandNLA.RademacherModel.walshCharacter_empty
#check @RandNLA.RademacherModel.walshCharacter_pair
#print axioms RandNLA.RademacherModel.walshCharacter_pair
#check @RandNLA.RademacherModel.walshCharacter_four
#print axioms RandNLA.RademacherModel.walshCharacter_four
#check @RandNLA.RademacherModel.walshCharacter_orthogonality
#print axioms RandNLA.RademacherModel.walshCharacter_orthogonality
#check @RandNLA.RademacherModel.walshCharacter_orthogonal_of_card_ne
#print axioms RandNLA.RademacherModel.walshCharacter_orthogonal_of_card_ne
#check @RandNLA.RademacherModel.walshCharacter_mean_zero
#print axioms RandNLA.RademacherModel.walshCharacter_mean_zero
#check @RandNLA.RademacherModel.quadraticForm_walsh_orthogonal
#print axioms RandNLA.RademacherModel.quadraticForm_walsh_orthogonal
#check @RandNLA.RademacherModel.quadraticForm_four_sign_orthogonal
#print axioms RandNLA.RademacherModel.quadraticForm_four_sign_orthogonal
#check @RandNLA.RademacherModel.four_sign_product_gram
#print axioms RandNLA.RademacherModel.four_sign_product_gram
#check @RandNLA.RademacherModel.four_distinct_sign_mean
#print axioms RandNLA.RademacherModel.four_distinct_sign_mean
#check @RandNLA.RademacherModel.distinctQuarticForm
#print axioms RandNLA.RademacherModel.distinctQuarticForm
#check @RandNLA.RademacherModel.distinctQuarticForm_mean
#print axioms RandNLA.RademacherModel.distinctQuarticForm_mean
#check @RandNLA.RademacherModel.quadraticForm_distinctQuarticForm_orthogonal
#print axioms RandNLA.RademacherModel.quadraticForm_distinctQuarticForm_orthogonal
#check @RandNLA.RademacherModel.quarticFiber
#print axioms RandNLA.RademacherModel.quarticFiber
#check @RandNLA.RademacherModel.four_sign_distinctQuarticForm_inner
#print axioms RandNLA.RademacherModel.four_sign_distinctQuarticForm_inner
#check @RandNLA.RademacherModel.distinctQuarticForm_second_moment
#print axioms RandNLA.RademacherModel.distinctQuarticForm_second_moment
#check @RandNLA.RademacherModel.walsh_polynomial_second_moment
#print axioms RandNLA.RademacherModel.walsh_polynomial_second_moment
#check @RandNLA.RademacherModel.fourDistinct
#print axioms RandNLA.RademacherModel.fourDistinct
#check @RandNLA.RademacherModel.rawDistinctQuartic
#print axioms RandNLA.RademacherModel.rawDistinctQuartic
#check @RandNLA.RademacherModel.rawDistinctQuartic_eq_distinctQuarticForm
#print axioms RandNLA.RademacherModel.rawDistinctQuartic_eq_distinctQuarticForm
#check @RandNLA.RademacherModel.quadraticForm_square_decomposition
#print axioms RandNLA.RademacherModel.quadraticForm_square_decomposition
#check @RandNLA.fourDistinct
#print axioms RandNLA.fourDistinct
#check @RandNLA.fourSet
#print axioms RandNLA.fourSet
#check @RandNLA.quarticFiberCoefficient
#print axioms RandNLA.quarticFiberCoefficient
#check @RandNLA.quarticFiberCoefficient_restrict
#print axioms RandNLA.quarticFiberCoefficient_restrict
#check @RandNLA.quarticFiberCoefficient_fourSet
#print axioms RandNLA.quarticFiberCoefficient_fourSet
#check @RandNLA.matchingSum
#print axioms RandNLA.matchingSum
#check @RandNLA.weightedMatchingSum
#print axioms RandNLA.weightedMatchingSum
#check @RandNLA.three_mul_weightedMatchingSum
#print axioms RandNLA.three_mul_weightedMatchingSum
#check @RandNLA.weightedMatchingSum_eq_third_distinctMatchingSq
#print axioms RandNLA.weightedMatchingSum_eq_third_distinctMatchingSq
#check @RandNLA.RademacherModel.rawDistinctQuartic_second_moment
#print axioms RandNLA.RademacherModel.rawDistinctQuartic_second_moment
#check @RandNLA.RademacherModel.quadraticForm_fourth_moment_eq_walsh
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_moment_eq_walsh
#check @RandNLA.RademacherModel.matrixFourthWalshIdentity
#print axioms RandNLA.RademacherModel.matrixFourthWalshIdentity
#check @RandNLA.RademacherModel.quadraticForm_fourth_central_moment_le_fifteen
#print axioms RandNLA.RademacherModel.quadraticForm_fourth_central_moment_le_fifteen
#check @RandNLA.MatrixCertificate.checkingLaw
#print axioms RandNLA.MatrixCertificate.checkingLaw
#check @RandNLA.MatrixCertificate.average
#print axioms RandNLA.MatrixCertificate.average
#check @RandNLA.MatrixCertificate.delta
#print axioms RandNLA.MatrixCertificate.delta
#check @RandNLA.MatrixCertificate.average_measurable
#print axioms RandNLA.MatrixCertificate.average_measurable
#check @RandNLA.MatrixCertificate.average_memLp
#print axioms RandNLA.MatrixCertificate.average_memLp
#check @RandNLA.MatrixCertificate.average_mean
#print axioms RandNLA.MatrixCertificate.average_mean
#check @RandNLA.MatrixCertificate.quadratic_variance_eq_offDiagonal
#print axioms RandNLA.MatrixCertificate.quadratic_variance_eq_offDiagonal
#check @RandNLA.MatrixCertificate.quadratic_variance_le_known_norm
#print axioms RandNLA.MatrixCertificate.quadratic_variance_le_known_norm
#check @RandNLA.MatrixCertificate.nested_variance_bounds
#print axioms RandNLA.MatrixCertificate.nested_variance_bounds
#check @RandNLA.MatrixCertificate.average_variance_of_action_fourth
#print axioms RandNLA.MatrixCertificate.average_variance_of_action_fourth
#check @RandNLA.MatrixCertificate.known_norm_coverage_of_action_fourth
#print axioms RandNLA.MatrixCertificate.known_norm_coverage_of_action_fourth
#check @RandNLA.MatrixCertificate.FrozenModel
#print axioms RandNLA.MatrixCertificate.FrozenModel
#check @RandNLA.MatrixCertificate.FrozenModel.mk
#check @RandNLA.MatrixCertificate.FrozenModel.Ha
#print axioms RandNLA.MatrixCertificate.FrozenModel.Ha
#check @RandNLA.MatrixCertificate.FrozenModel.H0
#print axioms RandNLA.MatrixCertificate.FrozenModel.H0
#check @RandNLA.MatrixCertificate.actionFourthBounds
#print axioms RandNLA.MatrixCertificate.actionFourthBounds
#check @RandNLA.MatrixCertificate.actionFourthBounds_of_zero_variance
#print axioms RandNLA.MatrixCertificate.actionFourthBounds_of_zero_variance
#check @RandNLA.MatrixCertificate.actionFourthBounds_of_zero_prior
#print axioms RandNLA.MatrixCertificate.actionFourthBounds_of_zero_prior
#check @RandNLA.MatrixCertificate.originalAverage
#print axioms RandNLA.MatrixCertificate.originalAverage
#check @RandNLA.MatrixCertificate.originalDelta
#print axioms RandNLA.MatrixCertificate.originalDelta
#check @RandNLA.MatrixCertificate.originalRadius
#print axioms RandNLA.MatrixCertificate.originalRadius
#check @RandNLA.MatrixCertificate.paidAverage
#print axioms RandNLA.MatrixCertificate.paidAverage
#check @RandNLA.MatrixCertificate.paidDelta
#print axioms RandNLA.MatrixCertificate.paidDelta
#check @RandNLA.MatrixCertificate.paidRadius
#print axioms RandNLA.MatrixCertificate.paidRadius
#check @RandNLA.MatrixCertificate.original_coverage_and_joint_harm_of_action_fourth
#print axioms RandNLA.MatrixCertificate.original_coverage_and_joint_harm_of_action_fourth
#check @RandNLA.MatrixCertificate.paid_coverage_and_joint_harm_of_action_fourth
#print axioms RandNLA.MatrixCertificate.paid_coverage_and_joint_harm_of_action_fourth
#check @RandNLA.MatrixCertificate.original_coverage_and_joint_harm_zero_prior
#print axioms RandNLA.MatrixCertificate.original_coverage_and_joint_harm_zero_prior
#check @RandNLA.MatrixCertificate.paid_coverage_and_joint_harm_zero_prior
#print axioms RandNLA.MatrixCertificate.paid_coverage_and_joint_harm_zero_prior
#check @RandNLA.MatrixCertificate.modelOfBases
#print axioms RandNLA.MatrixCertificate.modelOfBases
#check @RandNLA.MatrixCertificate.originalDelta_eq_fresh_mse_difference
#print axioms RandNLA.MatrixCertificate.originalDelta_eq_fresh_mse_difference
#check @RandNLA.MatrixCertificate.paidDelta_eq_fresh_mse_difference
#print axioms RandNLA.MatrixCertificate.paidDelta_eq_fresh_mse_difference
#check @RandNLA.MatrixCertificate.actionFourthBounds_of_coefficient_identity
#print axioms RandNLA.MatrixCertificate.actionFourthBounds_of_coefficient_identity
#check @RandNLA.MatrixCertificate.original_coverage_and_joint_harm_of_coefficient_identity
#print axioms RandNLA.MatrixCertificate.original_coverage_and_joint_harm_of_coefficient_identity
#check @RandNLA.MatrixCertificate.paid_coverage_and_joint_harm_of_coefficient_identity
#print axioms RandNLA.MatrixCertificate.paid_coverage_and_joint_harm_of_coefficient_identity
#check @RandNLA.MatrixCertificate.actionFourthBounds_proved
#print axioms RandNLA.MatrixCertificate.actionFourthBounds_proved
#check @RandNLA.MatrixCertificate.known_norm_average_variance
#print axioms RandNLA.MatrixCertificate.known_norm_average_variance
#check @RandNLA.MatrixCertificate.original_known_norm_certificate
#print axioms RandNLA.MatrixCertificate.original_known_norm_certificate
#check @RandNLA.MatrixCertificate.paid_known_norm_certificate
#print axioms RandNLA.MatrixCertificate.paid_known_norm_certificate
#check @RandNLA.cantelli_centered_of_second_moment
#print axioms RandNLA.cantelli_centered_of_second_moment
#check @RandNLA.upper_confidence_of_variance_envelope
#print axioms RandNLA.upper_confidence_of_variance_envelope
#check @RandNLA.norm_prior_confidence_of_variance_envelope
#print axioms RandNLA.norm_prior_confidence_of_variance_envelope
