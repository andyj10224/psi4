.. #
.. # @BEGIN LICENSE
.. #
.. # Psi4: an open-source quantum chemistry software package
.. #
.. # Copyright (c) 2007-2026 The Psi4 Developers.
.. #
.. # The copyrights for code used from other parties are included in
.. # the corresponding files.
.. #
.. # This file is part of Psi4.
.. #
.. # Psi4 is free software; you can redistribute it and/or modify
.. # it under the terms of the GNU Lesser General Public License as published by
.. # the Free Software Foundation, version 3.
.. #
.. # Psi4 is distributed in the hope that it will be useful,
.. # but WITHOUT ANY WARRANTY; without even the implied warranty of
.. # MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
.. # GNU Lesser General Public License for more details.
.. #
.. # You should have received a copy of the GNU Lesser General Public License along
.. # with Psi4; if not, write to the Free Software Foundation, Inc.,
.. # 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
.. #
.. # @END LICENSE
.. #

.. include:: autodoc_abbr_options_c.rst

.. index::
   single: DLPNO-CC
   single: DLPNO-CCSDT
   single: DLPNO-CCSDT(Q)
   single: DLPNO-CCSDTQ

.. _`sec:dlpnocc`:

DLPNO Coupled-Cluster Methods Through CCSDTQ
============================================

.. codeauthor:: Andy Jiang 
.. sectionauthor:: Andy Jiang

*Module:* :ref:`Keywords <apdx:dlpno>`, :ref:`PSI Variables <apdx:dlpno_psivar>`, :source:`DLPNO coupled-cluster methods <psi4/src/psi4/dlpno>`

Introduction
------------

The CCSD(T) method is considered the "gold standard" method of quantum chemistry,
often yielding chemically accurate (< 1 kcal/mol) results relative to experiment or
full configuration interaction (FCI) computations. Unfortunately, the high 
:math:`\mathcal{O}(N^{7})` scaling of the canonical gold-standard CCSD(T) method
limits its applicability for larger molecules.

The domain-based local pair natural orbital (DLPNO)-CCSD(T) approach of Neese and coworkers 
[Riplinger:2013:034106]_ [Riplinger:2013:134101]_ [Riplinger:2016:024109]_ 
[Guo:2018:011101]_ uses localized orbitals to exploit molecular sparsity for a linear-scaling approximation 
to canonical CCSD(T). These errors are controllable through user-set parameters. Computations on large molecules, 
such as crambin (636 atoms) [Riplinger:2013:134101]_ and insulin [Jiang:2024:082502]_ have been performed
with this algorithm. This algorithm was originally implemented in the ORCA software package, but it
is now available in |PSIfour|. |PSIfour| provides DLPNO-CCSD, DLPNO-CCSD(T0),
DLPNO-CCSD(T), DLPNO-CCSDT, DLPNO-CCSDT(Q0), DLPNO-CCSDT(Q), and DLPNO-CCSDTQ energies.

For a more comprehensive overview on local correlation and the DLPNO-CCSD(T) algorithm, the reader is referred
to the :ref:`DLPNO-MP2 <sec:dlpnomp2>` documentation, and the published work of Jiang et al. describing the
implementation of DLPNO-CCSD(T) in |Psifour| [Jiang:2024:082502]_.

An example input file for a DLPNO-CCSD computation is::
   
   memory 2 GB

   molecule h2o {
   0 1
   O
   H 1 1.0
   H 1 1.0 2 104.5
   symmetry c1
   }
   
   set basis cc-pvdz
   set scf_type df
   set freeze_core True
   set pno_convergence tight
   
   energy('dlpno-ccsd')

An example input file for a DLPNO-CCSD(T) computation is::

   memory 2 GB

   molecule h2o {
   0 1
   O
   H 1 1.0
   H 1 1.0 2 104.5
   symmetry c1
   }
   
   set basis cc-pvdz
   set scf_type df
   set freeze_core True
   set pno_convergence tight
   
   energy('dlpno-ccsd(t)') # dlpno-ccsd(t0) for the semicanonical (T0) computation

Two-stage Delta-PNO enrichment
------------------------------

The default pair selection uses MP2 occupations, trace and pair energy.
At the first selection, the energy test includes the contribution of
every orbital already retained. A direction with zero MP2 occupation
can still be important once different pairs couple.

On this experimental branch, coupled-cluster energies use both
|dlpno__dlpno_delta_pno| and |dlpno__dlpno_delta_pno_two_stage| by default.
The two switches control orbital selection independently of the frozen
sources controlled by |dlpno__dlpno_schur|.

* Before local MP2, one Jacobi response projects the semicanonical
  amplitudes of retained neighboring pairs into the untruncated pair
  domain. The two occupied Fock terms use |dlpno__f_cut|.
* After local MP2, the existing approximate CCSD response uses ring
  and quadratic terms inside the MP2 space. This second stage can only
  select directions that survived the first.

For final-stage enrichment alone, set |dlpno__dlpno_delta_pno_two_stage|
to false. For ordinary occupation selection, set |dlpno__dlpno_delta_pno|
to false and leave |dlpno__dlpno_pno_metric| at ``OCCUPATION``. The
``DELTA_PNO`` metric explicitly requests enrichment even when the main
switch is false. Other adaptive metrics retain their own selection unless
|dlpno__dlpno_delta_pno| is explicitly set to true.

The default |dlpno__t_cut_delta_pno| follows |dlpno__pno_convergence|.
An explicit value overrides the tier for both selections, even when
that value equals the registered default.

====================  ===================
PNO convergence       Delta-PNO threshold
====================  ===================
Loose, Normal         3.33e-5
Tight                 1.0e-5
Very Tight, Glacier   1.0e-6
====================  ===================

Both stages diagonalize the signed density change
:math:`D(T+\delta T)-D(T)` and retain eigenvectors by absolute
eigenvalue. |dlpno__t_cut_delta_pno| bounds the discarded sum of
absolute eigenvalues separately at each stage, with the usual diagonal
and core scaling. |dlpno__dlpno_delta_pno_guard| adds the independent
amplitude-norm safeguard. These responses select orbitals only.
The MP2 energy expression, pair classification rules and Schur
treatment are unchanged. Open-shell calculations keep their semi-internal density
in the baseline selection.

The parent amplitudes are shared once per unordered pair. Each worker
projects a single neighbor at a time. For a linear number of pairs with
bounded local domains and neighbor counts, the extra work and storage
are linear in system size. Larger retained spaces can increase the cost
of the subsequent CC iterations and higher excitations.

Higher-Order DLPNO Methods
--------------------------

Recent work [Jiang:2025:2386]_ [Jiang:2025:144102]_ [Jiang:2026:2825]_ has extended the
DLPNO framework to coupled-cluster methods beyond CCSD(T). The same locality principles
used for DLPNO-CCSD(T) are applied to full triples, perturbative quadruples, and full
quadruples, with local natural-orbital spaces constructed for each significant occupied
orbital tuple.

Pair screening at higher ranks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

|dlpno__pno_convergence| selects the pair and domain thresholds through
DLPNO-CCSDTQ, including the available Lambda variants. Explicit cutoffs
take precedence. The final PAO and auxiliary domains use |dlpno__t_cut_do|
and |dlpno__t_cut_mkn| at every rank. For diagonal pairs, |dlpno__t_cut_mkn_diag|
can add whole atoms to the fitting domain in the refined and final passes.
RHF and ROHF use the same domains for amplitudes and Lambda. Off-diagonal
pairs, triplets and quadruplets retain the ordinary population cutoff.
Set the diagonal cutoff to -1 for uniform fitting or to zero to include
every center on the diagonal. A value above the ordinary cutoff has no
effect on the domain.

The preliminary pair screen excludes diagonal enrichment. By default,
|dlpno__t_cut_do_pre| is twice the final overlap cutoff and
|dlpno__t_cut_mkn_pre| is 0.1 for Loose through Tight, 0.01 for Very_Tight
and 0.001 for Glacier. Setting |dlpno__t_cut_mkn| explicitly sets the
preliminary population cutoff to 100 times that value unless overridden.
Each explicit preliminary cutoff must be at least as large as its final
counterpart so that the preliminary domain fits inside the final domain.
To disable either screen, set both corresponding cutoffs to zero.

After the initial pair screen, the MP2 pair energy determines which retained
pairs are strong. Diagonal pairs stay strong. A triplet or quadruplet is active
only if every constituent pair is strong. For example, a weak :math:`ij` pair
makes :math:`iij` a frozen triplet with two weak pair occurrences. Permutations
and spin cases share the spatial classification.

|dlpno__triples_max_weak_pairs| and |dlpno__quads_max_weak_pairs| limit
the weak occurrences admitted at each rank. The defaults of 3 and 6
retain all eligible tuples. A limit of zero excludes frozen tuples and
their energies at that rank. Pair exclusions and spin restrictions still apply.

In both modes, perturbative increments include frozen triplet and quadruplet
:math:`(T_0)` and :math:`(Q_0)` energies once through the screened sums.
Their orbital cutoffs are |dlpno__t_cut_tno_pre| (default 1.0e-8) and
|dlpno__t_cut_qno_pre|. The residuals, updates, Pulay histories and
convergence checks use only active targets at each rank.

With |dlpno__dlpno_schur| true (the experimental default for coupled
cluster energies), the following rules apply to both references.

* The preliminary triples moments use strong and weak pairs. The preliminary
  quadruples moments also use active and frozen triples. Both the ordinary
  and Lambda energies include all admitted tuples. A frozen triple has no
  independent Lambda3 variable, so the asymmetric quadruples correction
  uses its unrelaxed bra.
* The singles and strong doubles equations keep all applicable terms from
  the retained weak amplitudes. In particular, frozen triples feed both
  equations and frozen quadruples feed doubles. Dipole and screened
  semicanonical pairs enter doubles only through the occupied Fock terms
  above |dlpno__f_cut|.
* In iterative (T) and (Q), only active tuples receive updates. A frozen
  neighbor contributes through a single occupied substitution with the
  bare Fock matrix. The same rule applies to the Lambda corrections.
* In full CCSDT and CCSDTQ, connected triples and quadruples contractions
  use strong pairs and active higher amplitudes. The only additional
  contribution from frozen amplitudes at rank :math:`r=3,4` is

  .. math::

     \Delta R_I^{(r)} = -\sum_{p=1}^{r}\sum_{m\ne i_p}^{I[p\to m]\ \mathrm{frozen}}
         f_{m i_p}\,\mathcal P_{I\gets I[p\to m]} T_{I[p\to m]}^{(r)} .

  Here :math:`I[p\to m]` replaces occupied index :math:`i_p` by :math:`m`.
  The projection restores the target virtual basis and index order.
  |dlpno__f_cut_t| and |dlpno__f_cut_q| screen the absolute Fock element
  at ranks three and four, respectively, in both perturbative and full
  iterations. ROHF uses the spin of the substituted index. Frozen
  quadruples do not enter the triples residual. The fixed Fock terms
  have zero derivative with respect to active amplitudes, and the
  connected Lambda contractions use the same active sources.

With |dlpno__dlpno_schur| false, the solver uses the original pair treatment
and discards frozen triples and quadruples after evaluating their energies.
The higher-rank equations use the same active targets in both modes.

The experimental |dlpno__dlpno_frozen_cc_energy| option defaults to false.
With this option and |dlpno__dlpno_schur| enabled, the projected energy
of the coupled solve is used for frozen higher ranks. For a two-body
Hamiltonian the spin-orbital CC correlation energy is

.. math::

   E_{\mathrm{CC}} = \sum_{ia} f_{ia} t_i^a
   + \frac14 \sum_{ijab}\langle ij\Vert ab\rangle
     (t_{ij}^{ab} + t_i^a t_j^b - t_i^b t_j^a).

Frozen sources affect this energy through the active equations.
DLPNO-CCSDT omits the additive screened triples estimate. DLPNO-CCSDT(Q)
uses that parent energy and retains its full perturbative increment,
including screened quadruplets. DLPNO-CCSDTQ omits both additive estimates.
The same rule applies to Lambda corrections. Perturbative stage variables
and the raw screened estimates remain available. The pair corrections
are unchanged. This model does not estimate the response of frozen doubles.
With Schur coupling disabled, frozen tuples are discarded and their
additive energies are retained regardless of this option.

The |dlpno__dlpno_fock_diagonal_singles| option selects
the Coulomb density in Jiang Eqs. 98–101 for both RHF and ROHF.

* ``NONE`` contracts singles in the target pair's PNO space.
* ``COULOMB`` (default) contracts the diagonal-pair singles directly. The same density
  dresses the occupied–occupied, occupied–virtual, virtual–occupied and
  virtual–virtual blocks. Exchange retains its original projection.

For target pair :math:`ij`, the RHF spin-summed density is

.. math::

   \rho_{Q_{ij}} = 2\sum_{m\in m_{ij}}\sum_{e\in mm}
                   B^{Q_{ij}}_{m e_{mm}} t_m^{e_{mm}} .

ROHF sums the allowed alpha and beta singles instead of multiplying by two.
The Lambda equations accumulate the four output derivatives before applying
the transpose of the diagonal density. The RHF implementation uses the local
transpose even when Schur feedback is disabled.

For connected triples and quadruples the same option controls the Coulomb
terms of the three local Fock blocks in Algorithm S2 and the corresponding
quadruples equations (including Eq. 91). For :math:`D=ijk,ijkl`,

.. math::

   \rho_{Q_D} = \sum_{m\in m_D}\sum_{e\in mm}
                 B^{Q_D}_{m e_{mm}} (t_{m\alpha}^{e_{mm}} + t_{m\beta}^{e_{mm}}),
   \qquad J^D_{xy}=\sum_{Q_D} B^{Q_D}_{xy}\rho_{Q_D} .

The external indices stay in their target spaces. The triples block in the
quadruples contribution to the triples residual uses the triplet density.
In CCSDT Lambda, the transposed triples Jacobian acts on Lambda3 with
the same dressed occupied and virtual matrices as the right equations.
The density depends only on singles at fixed orbitals. Its derivative
therefore contributes to Lambda1, with seeds from all three triples blocks. This affects CCSDT(Q)_L through the CCSDT amplitudes
and multipliers. The perturbative numerators and exchange contractions
retain their original projections.

Identical ordered auxiliary and occupied lists share one packed integral
block and one density per singles update across ranks. Target-specific
NAF rotations disable this sharing. Pair blocks follow |dlpno__write_qia_pno|.
Additional triplet and quadruplet blocks are held in memory and included
in the memory estimates. Frozen tuples require no additional blocks.

By default, closed- and open-shell calculations retain all auxiliary
functions on each selected atom. Set |dlpno__dlpno_naf| to true to compress
the local density-fitting factors with natural auxiliary functions (NAFs)
at all ranks.
|dlpno__t_cut_naf| bounds the discarded fraction of the positive Gram
spectrum in each domain (default 1.0e-6). This fraction is not an energy
tolerance. Zero keeps the full auxiliary rank.

The (T0) moment uses the three occupied-virtual blocks when their combined
dimension is smaller than the original auxiliary space. Connected triples,
(Q0) and connected quadruples use a common auxiliary basis **within each
tuple** for all occupied-occupied, occupied-virtual and virtual-virtual
factors. The virtual-virtual contribution includes both triangles. The
same projected factors enter the available Lambda equations at fixed
orbitals. Atom selection and the TNO and QNO truncations are unchanged.

When a PNO rank cuts a numerical null space of the pair density, the
lowest projected Fock eigenvectors complete the retained space. A tied
Fock shell at the boundary is retained as a unit. This applies to both
PNO selection passes in either mode.

Standalone MP2 is unchanged. One-particle density calculations default to
the complete pair space and reject an explicit request for Schur response.
The explicit adaptive all-pair mode retains its complete pair space.

Within the active tuples, the energy ranking selects orbital cutoffs.
The LEADING and TAIL suffixes refer to the two classes selected by
the 90% energy rule. Both classes iterate. The old STRONG and WEAK
spellings remain aliases for these cutoffs and the two TNO scales.
For the same quantity an explicit new spelling takes precedence over
the alias. An explicit absolute cutoff in either spelling takes
precedence over either scale. The weak-pair limits keep their names.

For an iterative DLPNO-CCSD(T) calculation that is the final requested method,
|dlpno__t_cut_tno_leading| (default ``1.0e-8``) and
|dlpno__t_cut_tno_tail| (default ``1.0e-7``) are the absolute TNO occupation
cutoffs for the two energy-ranked triplet classes. If DLPNO-CCSDT or a still
higher method is requested, both values are superseded by
|dlpno__t_cut_tno_full| (default ``3.33e-8``) while constructing the iterative
:math:`(T)` amplitudes that precede the full-:math:`T_3` calculation.
The multipliers ``T_CUT_TNO_LEADING_SCALE`` and
``T_CUT_TNO_TAIL_SCALE`` apply unless the corresponding absolute
cutoff is explicitly set. The effective cutoff is that scale multiplied by
|dlpno__t_cut_tno|. An explicitly set absolute cutoff takes precedence.

Analogously, when iterative DLPNO-CCSDT(Q) is the final requested method,
|dlpno__t_cut_qno_leading| (default ``3.33e-6``) and
|dlpno__t_cut_qno_tail| (default ``3.33e-6``) are the absolute QNO occupation
cutoffs for the energy-ranked quadruplet classes. The defaults are equal because
numerical tests found no meaningful accuracy benefit from tightening the leading
class alone. The separate options remain available for explicit tuning. If
DLPNO-CCSDTQ is requested, both are superseded by |dlpno__t_cut_qno_full|
(default ``3.33e-6``) while constructing the iterative :math:`(Q)` amplitudes
that precede the full-:math:`T_4` calculation. The semicanonical
``dlpno-ccsd(t0)`` and
``dlpno-ccsdt(q0)`` variants do not perform the corresponding iterative step.
These semicanonical-only controls apply only when the associated perturbative
method is the final requested method: DLPNO-CCSDT and higher always form the
iterative :math:`(T)` amplitudes, and DLPNO-CCSDTQ always forms the iterative
:math:`(Q)` amplitudes, before proceeding to full amplitudes of the next rank.

The default ``DLPNO_METRIC_SOLVE`` uses a condition-checked Cholesky
factorization. The spectral fallback and explicit ``SPECTRAL`` path use
an inverse square root with a relative eigenvalue cutoff of ``1.0e-14``.
Discarding nearly linearly dependent directions can change triples energies
compared with a direct solve.

For full triples and quadruples, |dlpno__r_convergence| applies to the largest
block RMS at each excitation rank. A single unconverged block can therefore
require additional iterations even when the average residual is small.

During iterative :math:`(T)` and :math:`(Q)`, ``T_CUT_ITER`` and ``T_CUT_ITER_Q``
allow updates to be skipped when the relative change in a tuple's energy is small.
On tentative convergence, |PSIfour| checks every active tuple at fixed
amplitudes. A failed check reactivates the affected tuples and their coupled
neighbors and resumes the iterations.
Setting the corresponding threshold to zero disables this screening.

Energy variables and intermediate stages
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For DLPNO-CCSDT and higher, the requested method and the reference retain
their usual energy variables. For example, a DLPNO-CCSDTQ calculation returns
``CCSDTQ TOTAL ENERGY`` and ``CURRENT ENERGY``. Its intermediate energies
are available as ``DLPNO CCSDT STAGE TOTAL ENERGY`` and
``DLPNO CCSDT(Q) STAGE TOTAL ENERGY``. The same naming applies to the MP2,
CCSD, CCSD(T) and CCSDT(Q0) stages and their correlation energies.
``CC T1 DIAGNOSTIC`` uses the final singles amplitudes. The earlier CCSD
value is available as ``DLPNO CCSD STAGE T1 DIAGNOSTIC``.

The stage energies use the thresholds of the parent calculation. For a
standalone lower-level energy, request that method separately. CBS assembly
only reuses the HF energy from a post-(T) calculation for other methods.
Standalone semicanonical calculations use ``CCSD(T0) TOTAL ENERGY`` and
``(T0) CORRECTION ENERGY`` or their Q0 counterparts.
``DLPNO SEMICANONICAL (Q0) ENERGY`` includes the contribution reported as
``DLPNO SCREENED QUADRUPLETS ENERGY``.

.. versionchanged:: 1.12

   For ``energy('dlpno-ccsd(t0)')``, update scripts to read the semicanonical
   QCVariables below. The former aliases are now reserved for iterative (T).

   * Replace ``CCSD(T) TOTAL ENERGY`` with ``CCSD(T0) TOTAL ENERGY``.
   * Replace ``CCSD(T) CORRELATION ENERGY`` with ``CCSD(T0) CORRELATION ENERGY``.
   * Replace ``(T) CORRECTION ENERGY`` with ``(T0) CORRECTION ENERGY``.

.. warning::

   User-specified ``T_CUT_TNO_LEADING`` or ``T_CUT_TNO_TAIL`` values are ignored
   when DLPNO-CCSDT or higher is requested. ``T_CUT_TNO_FULL`` controls both
   triplet classes at every |dlpno__pno_convergence| setting. Likewise, user-specified ``T_CUT_QNO_LEADING`` or
   ``T_CUT_QNO_TAIL`` values are ignored for DLPNO-CCSDTQ, where
   ``T_CUT_QNO_FULL`` controls both quadruplet classes.

DLPNO-CCSDT
~~~~~~~~~~~

Singles and doubles amplitudes (:math:`t_i^a` and :math:`t_{ij}^{ab}`) in pair natural
orbital (PNO) spaces, together with triples amplitudes (:math:`t_{ijk}^{abc}`) in triples
natural orbital (TNO) spaces from a preceding DLPNO-CCSD(T) computation, provide the
initial guess for solving the CCSDT residual equations [Jiang:2025:2386]_. For tractability,
the triples amplitudes are commonly recomputed with the looser TNO occupation cutoff
|dlpno__t_cut_tno_full| (default ``3.33e-8``) than is used for the perturbative triples
correction. DLPNO-CCSDT is asymptotically linear-scaling, and near-linear behavior can
emerge at relatively small system sizes for sparse systems such as water clusters.

An example input file for a DLPNO-CCSDT computation is::

   memory 2 GB

   molecule h2o {
   0 1
   O
   H 1 0.96
   H 1 0.96 2 104.5
   }

   set basis cc-pvdz
   set scf_type df
   set freeze_core true
   set t_cut_tno_full 3.33e-8

   energy('dlpno-ccsdt')

DLPNO-CCSDT(Q)
~~~~~~~~~~~~~~

The pair-natural-orbital framework can also be applied to interacting occupied-orbital
quadruplets (:math:`ijkl`). Quadruples natural orbitals (QNOs) are obtained by
diagonalizing an averaged pair-density matrix and are retained according to their
occupation numbers using |dlpno__t_cut_qno| (default ``3.33e-7``).

.. math::
   :label: Quadruples Density Matrix

   D_{ijkl} &= \frac{1}{6} [D_{ij} + D_{jk} + D_{ik} + D_{il} + D_{jl} + D_{kl}].

More information on the pair-density matrices can be found in the
:ref:`DLPNO-MP2 <sec:dlpnomp2>` documentation. The perturbative quadruples amplitudes
[Bomble:2005:054101]_ are evaluated in QNO spaces using singles, doubles, and triples
amplitudes from a preceding DLPNO-CCSDT computation [Jiang:2025:144102]_. The DLPNO
formulation reduces the asymptotic system-size scaling of the canonical
:math:`\mathcal{O}(N^9)` CCSDT(Q) correction to linear scaling.

An example input file for an iterative DLPNO-CCSDT(Q) computation is::

   memory 2 GB

   molecule h2o {
   0 1
   O
   H 1 0.96
   H 1 0.96 2 104.5
   }

   set basis cc-pvdz
   set scf_type df
   set freeze_core true
   set t_cut_tno_full 3.33e-8
   set t_cut_qno 3.33e-7

   energy('dlpno-ccsdt(q)')  # Use dlpno-ccsdt(q0) for the semicanonical (Q0) correction

Representative Semibullvalene Calculation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Cope rearrangement of semibullvalene provides a representative small-molecule
application of post-CCSD(T) local correlation. Fishman *et al.* used this reaction to
benchmark canonical and LNO-based higher-order coupled-cluster methods
[Fishman:2026:3233]_. A corresponding frozen-core |PSIfour| calculation used the same
equilibrium and transition-state geometries, modified ``cc-pVDZ(p,p)`` primary basis,
default post-CCSD(T) thresholds, 16 OpenMP threads, and an AMD EPYC 9534 processor.

The table below compares post-CCSD(T) contributions to the barrier height. All values are
in :math:`\mathrm{kcal\,mol^{-1}}`; the error column is the absolute error in the combined
:math:`\mathrm{CCSDT(Q)}-\mathrm{CCSD(T)}` contribution relative to the canonical value.
Comparing increments, rather than total energies from different local-correlation models,
isolates the higher-order triples and quadruples effects of interest.

.. list-table:: Semibullvalene post-CCSD(T) barrier-height contributions.
   :header-rows: 1
   :widths: 27 18 18 22 15

   * - Method
     - :math:`\mathrm{CCSDT}-\mathrm{CCSD(T)}`
     - :math:`\mathrm{CCSDT(Q)}-\mathrm{CCSDT}`
     - :math:`\mathrm{CCSDT(Q)}-\mathrm{CCSD(T)}`
     - Absolute error
   * - Canonical [Fishman:2026:3233]_
     - 0.139
     - -0.268
     - -0.129
     - --
   * - LNO Loose [Fishman:2026:3233]_
     - 0.104
     - -0.220
     - -0.116
     - 0.013
   * - LNO Normal [Fishman:2026:3233]_
     - 0.152
     - -0.255
     - -0.103
     - 0.026
   * - |PSIfour| DLPNO
     - 0.110
     - -0.264
     - -0.154
     - 0.025

For this example, the DLPNO quadruples contribution differs from the canonical value by
only :math:`0.004\ \mathrm{kcal\,mol^{-1}}`. Its combined post-CCSD(T) error is
:math:`0.025\ \mathrm{kcal\,mol^{-1}}`, comparable to the
:math:`0.026\ \mathrm{kcal\,mol^{-1}}` LNO Normal error and somewhat larger than the
:math:`0.013\ \mathrm{kcal\,mol^{-1}}` LNO Loose error. The resulting Psi4
DLPNO-CCSDT(Q) barrier is :math:`6.545\ \mathrm{kcal\,mol^{-1}}`.

The calculation contains 16 atoms and 56 electrons. The 112-function primary basis gives
28 doubly occupied and 84 canonical virtual orbitals; freezing eight carbon core orbitals
leaves 20 active occupied orbitals. The correlation and SCF density-fitting bases contain
560 and 744 auxiliary functions, respectively. Local natural-orbital compression and the
reported resource estimates are summarized below. Parentheses give minimum--maximum
numbers of retained natural orbitals.

.. list-table:: Local-space sizes and resources for the semibullvalene calculations.
   :header-rows: 1
   :widths: 44 28 28

   * - Quantity
     - Equilibrium structure
     - Transition state
   * - Active occupied / canonical virtual orbitals
     - 20 / 84
     - 20 / 84
   * - Retained triplets
     - 1520 of 1520
     - 1520 of 1520
   * - Leading triplets
     - 619 (40.7%)
     - 672 (44.2%)
   * - Full-:math:`T_3` TNOs per triplet, average (range)
     - 32 (18--44)
     - 35 (18--53)
   * - Retained quadruplets after energy screening
     - 6670 of 8455 (78.9%)
     - 7048 of 8455 (83.4%)
   * - Leading quadruplets among retained quadruplets
     - 2055 (30.8%)
     - 2603 (36.9%)
   * - :math:`(Q0)` QNOs per quadruplet, average (range)
     - 32 (21--41)
     - 35 (21--48)
   * - Iterative-:math:`(Q)` QNOs per quadruplet, average (range)
     - 17 (12--24)
     - 19 (12--28)
   * - Estimated resident memory
     - 14.6 GB
     - 20.8 GB
   * - Estimated peak memory
     - 16.9 GB
     - 24.6 GB
   * - Wall time, 16 threads
     - 56 min 44 s
     - 80 min 48 s

The values above are |PSIfour|'s internal memory estimates rather than operating-system
maximum-resident-set measurements. On both structures, nearly all wall time
is concentrated in three stages. Construction of the quadruples source and semicanonical
:math:`T_4` amplitudes (the ``gamma ijkl`` timer) required 1573 s (46%) and 2337 s (48%)
for the equilibrium and transition structures, respectively. The iterative CCSDT stage
required 1260 s (37%) and 1498 s (31%), with construction of the :math:`R_3` residual
accounting for most of that time. Finally, the iterative :math:`(Q)` stage required 481 s
(14%) and 918 s (19%); its repeated :math:`(Q)` energy contractions were the dominant
substep. SCF, PNO construction, lower-rank CCSD iterations, and TNO/QNO transformations
were comparatively inexpensive for this case.

DLPNO-CCSDTQ
~~~~~~~~~~~~

DLPNO-CCSDTQ iteratively solves the full quadruples-amplitude equations in local QNO
spaces [Jiang:2026:2825]_. The full-quadruples QNO space is controlled by
|dlpno__t_cut_qno_full| (default ``3.33e-6``). Extended pair natural orbitals (XPNOs)
are additionally constructed to project selected quadruples amplitudes into extended
pair domains for the computationally dominant contractions. Their occupation cutoff is
controlled by |dlpno__t_cut_xpno|, which defaults to three times
|dlpno__t_cut_qno_full| (approximately ``1.0e-5``). The same XPNO cutoff
applies to diagonal and off-diagonal spectator pairs.

In the hole-hole ladder (Eqs. 83–85), terms whose source and target are
the same quadruplet act directly in the target QNOs. A projection through
truncated XPNOs would discard components of the amplitude. RHF retains
both the direct and exchanged occupied-pair orderings for distinct indices,
counting identical indices once. ROHF combines the signed contributions
for each spin quadruplet on its packed amplitude. Couplings to other
quadruplets still use the shared XPNOs.

The ROHF solver shares a SOMO-augmented QNO basis across the allowed
AAAA, AAAB, AABB, BBBA and BBBB spin cases of each spatial quadruplet.
The iterative (Q) amplitudes initialize :math:`T_4`. Each coupled iteration
feeds :math:`T_4` back into the doubles and triples residuals and tests all
four residual ranks and the energy for convergence. The reported
``Q CORRECTION ENERGY`` is the difference between CCSDTQ and CCSDT in
the same orbitals.

During the singles and doubles microiterations, the bare :math:`T_4` term
in :math:`R_2` (Eq. 93 of [Jiang:2026:2825]_) stays fixed. Both solvers
rebuild it after each quadruples update and recompute the lower-rank terms
on every pass. For the :math:`T_4` contribution to :math:`R_3` (Eqs. 94–96),
the solvers can contract in QNOs before projecting the free indices. For example,
with :math:`S_{aA}=\langle a_{\mathrm{TNO}}|A_{\mathrm{QNO}}\rangle`,

.. math::

   u_E = \sum_e S_{eE} K_e, \qquad
   W_{ABC} = \sum_E u_E T_{EABC}, \qquad
   \Delta R_{abc} = \sum_{ABC} S_{aA}S_{bB}S_{cC} W_{ABC}.

This avoids caching a fourth-power TNO tensor for each neighbor. ROHF
combines signed vectors only for matching source and target spin blocks
and virtual orderings. The two-index contraction in Eq. 95 transforms
both contracted legs of the dressed integral into QNOs first. When
:math:`u` particle terms share a source and :math:`n_Q/n_T \ge 1 + 1/u`,
they instead reuse one short-lived projection to the smaller TNO space.
This choice changes only the contraction order.

After iterative :math:`(Q)`, ROHF DLPNO-CCSDTQ stores both :math:`T_4` and
:math:`R_4` as ordered same-spin virtual tuples. Each block with :math:`p`
alpha and :math:`4-p` beta indices requires
:math:`\binom{n_Q-n_{\mathrm{SOMO}}}{p}\binom{n_Q}{4-p}` entries per tensor.
Multiplication by :math:`\sqrt{p! (4-p)!}` preserves the dense inner product
for residual norms and DIIS. The RMS denominator remains :math:`n_Q^2`.
The Jacobi update operates directly on these entries. ``EXTRAPOLATE_T4``
controls their inclusion in DIIS independently of how they are stored.

In Eqs. 93, 94 and 96, signed permutations contribute directly to the
lower-rank contractions. Eq. 95 and the dense quadruples contractions
expand individual blocks as needed. In Eqs. 83–85, transforming one
virtual pair at a time keeps the XPNO targets packed. The SOMO restriction
applies in QNOs on return from the common XPNO space.

In ROHF CCSDT and CCSDTQ the same convention applies to the triples.
For :math:`p` alpha slots, each active block stores
:math:`\binom{n_T-n_{\rm SOMO}}{p}\binom{n_T}{3-p}` entries, weighted
by :math:`\sqrt{p!(3-p)!}`. The solver converts the iterative :math:`(T)`
guess one block at a time. Both :math:`T_3` and :math:`R_3` remain packed
between contractions. The :math:`(Q)` and :math:`(Q)_\Lambda` energy
contractions expand the requested right or left source before projection.

In RO-CCSDTQ each worker reuses canonical :math:`T_3` and pair
:math:`\Delta M` projections across spin orientations of one spatial
quadruplet. It sums the E and F terms over occupied neighbors before
applying their common virtual permutations. The R4 workspace estimate
includes the domain-local tensors.

RHF keeps dense spatial amplitudes for contractions. To preserve the
Pulay metric, DIIS uses an orthonormal basis for the range of the
spin projector in each virtual permutation orbit. For triples this leaves
five components for :math:`abc` and two for :math:`aab`. For quadruples
it leaves fourteen for :math:`abcd`, five for :math:`aabc` and two for
:math:`aabb`, with distinct letters denoting distinct orbitals.
All other patterns vanish. The solver also stores :math:`R_4` in this
basis. The XPNO ladder adds each contribution after the corresponding
pair permutation, so only one residual block per worker needs expansion
for the Jacobi update. Both disk and in-core DIIS use the same coordinates.
The perturbative solvers separately compress their fixed moments. The
mutable :math:`T_3` and :math:`T_4` iterates, their neighbor projections
and all RMS convergence tests retain their dense definitions.

For :math:`(T)` and :math:`(T)_\Lambda`, let :math:`B` have orthonormal
columns spanning the retained virtual permutations. The RHF spin sum
in Eq. 53 removes the fully symmetric component from each energy moment.
Thus :math:`\langle \bar V,T_3\rangle =
\langle B^T\bar V,B^T T_3\rangle`, with the same identity for the
left moment. The solver forms :math:`B^T T_3` once per triplet for both
energies. The RHF residual still uses the original :math:`W`.
ROHF checks the equal-spin exchange relations of :math:`W,V,L`
independently after SOMO masking. The energy projection sums all signed
images of the current iterate. The residual expands only its own
:math:`W` block.

For :math:`(Q)` and :math:`(Q)_\Lambda`, ROHF stores the antisymmetrized
:math:`\Gamma_4` of Eq. 19 in the ordered spin basis described above.
RHF first tries the equivalent virtual columns of repeated occupied
labels. An equal pair needs :math:`n_Q(n_Q+1)/2` entries per pair of
remaining virtual labels. Otherwise the solver tests the RHF quadruples
spin basis. Eq. 62 uses the full source, so agreement of the energy
alone cannot justify dropping a direction.

For ROHF triples and RHF quadruples the solver checks reconstruction
against the original moment at construction. It retains a dense block
if the largest absolute difference exceeds 64 times double-precision
machine epsilon times the largest absolute element, or if the comparison
is nonfinite. Memory preflight allows for all such blocks to remain dense.
The output reports actual storage and the number of dense blocks. The
disk path appends each immutable :math:`\Gamma_4` once, separately from
the fixed offsets of the current :math:`T_4` amplitudes.

Set ``PRINT 2`` to see individual phase timings. At the default print level,
phases lasting at least one minute report their elapsed time.

An example input file for a DLPNO-CCSDTQ computation is::

   memory 2 GB

   molecule h2o {
   0 1
   O
   H 1 0.96
   H 1 0.96 2 104.5
   }

   set basis cc-pvdz
   set scf_type df
   set freeze_core true
   set t_cut_tno_full 3.33e-8
   set t_cut_qno 3.33e-7
   set t_cut_qno_full 3.33e-6
   set t_cut_xpno 1.0e-5

   energy('dlpno-ccsdtq')

Representative Benzene-Dimer DLPNO-CCSDTQ Calculation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A cofacial benzene sandwich dimer with a 3.9 Angstrom interplanar separation
provides a representative noncovalent test of the complete local hierarchy through
DLPNO-CCSDTQ. The calculations used the frozen-core ``cc-pVDZ`` basis,
the post-CCSD(T) thresholds listed below, Pipek--Mezey localized orbitals, direct SCF, energy
and residual convergence thresholds of ``1.0e-7``, and 48 OpenMP threads on an
AMD Genoa node. The dimer and counterpoise (CP) monomer calculations each used
228 primary basis functions; 114 of the CP-monomer functions were ghosts on the
partner fragment. The non-counterpoise (noCP) monomer used 114 primary basis
functions.

The benchmark used the same XPNO occupation cutoff for diagonal and off-diagonal
pairs. The reported energies predate the direct QNO treatment of the diagonal
hole-hole ladder and the use of diagonal-pair singles for Coulomb dressing.

For the symmetric dimer, the interaction energies were evaluated as

.. math::

   \Delta E_\mathrm{int}^\mathrm{CP}
      = E_{AB}^{AB} - 2 E_A^{AB},
   \qquad
   \Delta E_\mathrm{int}^\mathrm{noCP}
      = E_{AB}^{AB} - 2 E_A^A.

Negative values are attractive. The absolute CP and noCP interaction energies
differ because the latter retain basis-set superposition error, but the focal-point
increments from the higher-order correlation models are much less sensitive to the
counterpoise convention.

.. list-table:: Benzene-dimer interaction energies and post-CCSD(T) focal-point increments.
   :header-rows: 1
   :widths: 46 18 18 18

   * - Quantity
     - CP
     - noCP
     - Absolute difference
   * - :math:`\Delta E_\mathrm{int}[\mathrm{CCSD(T)}]`
     - 0.207
     - -1.081
     - 1.288
   * - :math:`\Delta E_\mathrm{int}[\mathrm{CCSDT}]`
     - 0.256
     - -1.009
     - 1.265
   * - :math:`\Delta E_\mathrm{int}[\mathrm{CCSDT(Q)}]`
     - 0.217
     - -1.055
     - 1.271
   * - :math:`\Delta E_\mathrm{int}[\mathrm{CCSDTQ}]`
     - -0.183
     - -1.457
     - 1.273
   * - :math:`\mathrm{CCSDT}-\mathrm{CCSD(T)}`
     - 0.049
     - 0.071
     - 0.022
   * - :math:`\mathrm{CCSDT(Q)}-\mathrm{CCSDT}`
     - -0.039
     - -0.045
     - 0.006
   * - :math:`\mathrm{CCSDTQ}-\mathrm{CCSDT(Q)}`
     - -0.400
     - -0.402
     - 0.002
   * - :math:`\mathrm{CCSDTQ}-\mathrm{CCSD(T)}`
     - -0.391
     - -0.376
     - 0.015

All values in the preceding table are in :math:`\mathrm{kcal\,mol^{-1}}`.
In particular, the full-quadruples increment relative to perturbative quadruples
changes by only :math:`0.002\ \mathrm{kcal\,mol^{-1}}` between CP and noCP,
while the complete post-CCSD(T) contribution changes by
:math:`0.015\ \mathrm{kcal\,mol^{-1}}`.

The resource profile is summarized below. The memory values are |PSIfour|'s internal
peak estimates for each stage, rather than operating-system maximum-resident-set
measurements. All three calculations wrote the largest TNO- and QNO-basis density-fitting
integrals to disk.

.. list-table:: Local-space sizes and resources for the benzene-dimer calculations.
   :header-rows: 1
   :widths: 43 19 19 19

   * - Quantity
     - Dimer
     - CP monomer
     - noCP monomer
   * - Primary basis functions
     - 228
     - 228 (114 ghost)
     - 114
   * - Active occupied / canonical virtual orbitals
     - 30 / 186
     - 15 / 207
     - 15 / 93
   * - Retained triplets
     - 4132 of 4930
     - 665 of 665
     - 665 of 665
   * - Leading triplets
     - 568 (13.7%)
     - 270 (40.6%)
     - 270 (40.6%)
   * - Retained quadruplets
     - 8652 of 40020
     - 2552 of 2835
     - 2550 of 2835
   * - Leading quadruplets
     - 1625 (18.8%)
     - 752 (29.5%)
     - 752 (29.5%)
   * - Estimated DLPNO-CCSDT peak memory
     - 89.1 GB
     - 48.0 GB
     - 42.4 GB
   * - Estimated DLPNO-CCSDT(Q) peak memory
     - 113.5 GB
     - 41.4 GB
     - 40.7 GB
   * - Estimated DLPNO-CCSDTQ peak memory
     - 446.7 GB
     - 324.5 GB
     - 286.7 GB
   * - DLPNO-CCSDT wall time
     - 51 min 54 s
     - 6 min 39 s
     - 6 min 18 s
   * - ``gamma ijkl`` wall time
     - 38 min 14 s
     - 10 min 27 s
     - 10 min 20 s
   * - Iterative-(Q) wall time
     - 16 min 21 s
     - 5 min 25 s
     - 5 min 27 s
   * - DLPNO-CCSDTQ wall time
     - 4 d 2 h 25 min
     - 10 h 19 min
     - 9 h 19 min
   * - Total wall time
     - 4 d 4 h 13 min
     - 10 h 43 min
     - 9 h 42 min
   * - Full-quadruples iterations
     - 69
     - 24
     - 24

The dimer timing is conservative for this input: it explicitly set
|dlpno__extrapolate_t4| to ``FALSE``, excluding the :math:`T_4` amplitudes
from DIIS, whereas both monomer calculations used the default ``TRUE`` setting.
Consequently, the dimer required 69 full-quadruples iterations and spent about
98 hours in the DLPNO-CCSDTQ stage alone. Including :math:`T_4` in DIIS
normally improves convergence at the cost of larger DIIS vectors. The monomer
comparison also shows the cost of the ghost basis: the CP monomer required about
10% more wall time and a 13% larger estimated DLPNO-CCSDTQ peak than the noCP
monomer.

.. note::

   These calculations used ``T_CUT_TNO_STRONG = T_CUT_TNO_WEAK = 1.0e-7``,
   ``T_CUT_QNO_STRONG = T_CUT_QNO_WEAK = T_CUT_QNO_FULL = 3.33e-6``, and
   ``T_CUT_XPNO = 9.99e-6``. To reproduce these occupation cutoffs in the current
   DLPNO-CCSDTQ implementation, set ``T_CUT_TNO_FULL = 1.0e-7``,
   ``T_CUT_QNO_FULL = 3.33e-6``, and ``T_CUT_XPNO = 9.99e-6``.
   Use ``DLPNO_FOCK_DIAGONAL_SINGLES = NONE`` for the older singles projection.
   The tables retain the original benchmark units. Current memory estimates
   are reported in GiB (one GiB is :math:`2^{30}` bytes).

Reuse of local domains and triples intermediates
------------------------------------------------

The closed- and open-shell energy algorithms reuse Mulliken populations
for each fixed set of localized orbitals. A Brueckner orbital update
requires new populations. Triples and quadruples build their fitting and
PAO domains from these populations and the differential overlap integrals
using the cutoffs for each stage. The RO triples domains also include
the appended SOMOs as beta virtuals.

The LMO domains, auxiliary-center PAO pair lists, and dipole pair energies
are built in parallel. Each dipole pair :math:`i < j` supplies both
symmetric entries, with a reduction for the number of retained
SOMO-containing pairs. Pair contractions and the construction of the
triples intermediates use the sorted cost lists directly, avoiding a
separate copy of the ordered indices.

**Density fitting and pairs.** For an AO list :math:`A`, the fit
:math:`S_{AA} C^{\mathrm{fit}}_{A i} = (S C)_{A i}` is solved once for
the union of occupied columns requested by centers with that list.
When the PAO-side AO list covers :math:`A`, the first occupied transform
for :math:`(Q|iu)` also supplies the columns needed for :math:`(Q|ij)`.
Missing blocks and blocks with changed AO or occupied lists are rebuilt.

Identical ordered PAO domains can share canonical frames within a pass.
The semicanonical exchange build chooses the cheaper order of the virtual
transformations. The PNO energy test grows the transformed prefix in
blocks and adds each retained row and column once. Each PNO overlap row
uses one left transformation on the union of partner domains, reverting
to individual products for large work buffers. Strong pairs share the
first virtual transformation between the pair and extended domains.
The mixed exchange integral uses only the PAOs of the coupled pair.
Frozen weak pairs retain their MP2 amplitudes and are omitted from CCSD
DIIS. In the closed-shell singles dressing, the product of the pair
interaction and projected singles in Eq. 95 of Jiang *et al.* is formed
once per pair. Both orientations of the occupied intermediate in Eq. 82
are retained when solving the Lambda equations.

**CCSD intermediates and timings.** The setup table reports the one-time
PNO integral and overlap transformations. The intermediate table sums
wall times over the iterations of one CCSD solve. Equation numbers refer
to [Jiang:2024:082502]_. In the open-shell table they identify the
corresponding closed-shell expressions. The orbital-energy updates use
Eqs. 103 and 106, while the RO updates use spin-dependent diagonal Fock
elements as in Eqs. 104 and 107. The correlation energy row includes the
singles Fock contribution for non-Brillouin references.

The doubles residual time includes the virtual Fock contraction (Eq. 85)
and the on-the-fly transformation in Eq. 93. The separately timed
:math:`\beta`, :math:`\gamma`, :math:`\delta` and occupied Fock builds
are excluded from that row. Both spin treatments reuse the half-transformed
PAO overlap in the semi-direct evaluation of Eq. 65. The RO contractions
apply the spin masks to private copies of the projected overlap.
The iteration columns ``Max RMS1`` and ``Max RMS2`` give the largest
block RMS over occupied orbitals and ordered pairs, including spin blocks.

**CCSD memory.** The estimate reports decimal GB of numerical storage.
The peak is the largest of the integral, overlap and iteration estimates.
These include the retained matrices and the workspace needed in each
phase. The iteration estimate uses the larger of the contraction and DIIS
workspaces. The disk read buffers are already included in the contraction
workspace. Thread-local estimates use the largest pair buffers per worker.
The estimates exclude container, allocator and external library overhead
and do not measure process resident memory.

For a pair rank :math:`v_{ij}`, one CCSD DIIS vector contains

.. math::

   N_{\rm DIIS} = n_s \sum_i v_{ii}
      + n_d \sum_{(i,j)\,\mathrm{strong}} v_{ij}^2 .

Here :math:`(n_s,n_d)` is :math:`(1,1)` for closed shells and
:math:`(2,3)` for RO, with SOMOs included in the RO ranks. The history
holds a solution and residual per slot. The preceding spin-free PNO-LMP2
solve includes all retained ordered pairs before the strong-pair screen.

With ``DLPNO_TOGGLE_MEMORY true``, the code first tries the requested
storage settings, then considers semi-direct overlaps and disk storage
of :math:`(Q|ma)` and :math:`(Q|ab)` independently. Each choice includes
the cost of reading and unpacking any disk-backed blocks. The first
layout within 90% of the memory budget is used. With automatic selection
disabled the requested layout is retained and an over-budget estimate
produces a warning.

**Experimental frozen pair sources and MP2 completion.**
The following model applies when |dlpno__dlpno_schur| is true.
For each screened semicanonical pair :math:`C`, reconstruct neighboring
dipole amplitudes from signed transition dipoles. Retain the original
screening decision. With :math:`I` denoting all iterative MP2 pairs,
:math:`D` the distant pairs and :math:`D_C` the positive-gap diagonal,
the forward substitution is

.. math::

   t_C = -D_C^{-1}(K_C + A_{CD}t_D), \qquad
   R_I = K_I + A_{II}t_I + A_{IC}t_C .

The off-diagonal blocks contain minus the occupied Fock element times
the two virtual-space overlaps. Build :math:`A_{IC}t_C` once per MP2
solve. The reciprocal Schur term
:math:`-A_{IC}D_C^{-1}A_{CI}` is omitted. With bounded domains and
bounded |dlpno__f_cut| neighbor counts, the extra contractions scale with
the number of target pairs. The initial pair tables still have quadratic size.

After selecting strong pairs and the final CC virtual spaces, form the
following additional source once for each strong target :math:`ij`.

.. math::

   C_{ij} = -\sum_{k:\,kj\in C\cup D} f_{ik}\,\mathcal P_{ij} t_{kj}
            -\sum_{k:\,ik\in C\cup D} f_{jk}\,\mathcal P_{ij} t_{ik} .

Here :math:`\mathcal P_{ij}` projects both virtual indices into the
target PNO basis. Both sums require :math:`|f|>` |dlpno__f_cut| and
both contribute on the diagonal. ROHF uses the Fock matrix of the
replaced spin and antisymmetrizes equal-spin amplitudes. The solver
releases the screened amplitudes and adds :math:`C_{ij}` to every
CC doubles residual, including the doubles equations in CCSDT and
CCSDTQ. ``DLPNO SCREENED R2 SOURCE NORM`` reports the Frobenius norm
over ordered targets and spin blocks. The fixed term has zero derivative
with respect to the iterated CC amplitudes.

Let :math:`U` be the second PNO transformation, from the final CC basis
:math:`S` into the larger PNO-LMP2 basis :math:`L`. The CC residuals,
including iterative triples and quadruples feedback, use :math:`S`.
The strong-pair DIIS solution vectors and the pair energy use

.. math::

   T^L = T_{\rm MP2}^L + U(T^S-U^T T_{\rm MP2}^L U)U^T .

The DIIS errors stay small. The solution history costs an additional
:math:`n_d\sum_{\rm strong}(v_L^2-v_S^2)` doubles per slot. Use the
large pair frame in Eq. 102 of [Jiang:2024:082502]_, projecting singles
directly from the diagonal domains. Only the first doubles truncation
loss remains in the MP2 correction. For ROHF the MP2 complement covers
external orbitals and the RCCSD solver supplies the semi-internal blocks.

The perturbative triples and quadruples stages use completed doubles.
The default limits admit up to three and six weak pair occurrences, respectively. In the ROHF CCSDT iterations, the
triples contribution to the doubles residual stays in the smaller PNO
space. The three spin blocks of the updated doubles use the same MP2
completion, DIIS and correlation energy expression as in ROHF CCSD.
The subsequent (Q) calculation uses the completed doubles. In ROHF
CCSDTQ the :math:`T_4` contribution to the doubles residual also stays
in the smaller space. The same completion and projection steps apply
after the coupled doubles update.

**Stationarity of the closed-shell pair amplitudes.**
With |dlpno__dlpno_schur| and Lambda enabled, the RHF CC adjoint transposes
the actual residual contractions of [Jiang:2024:082502]_, Eqs. 70--102,
using the spin convention of [Toth:2026:7667]_. The transpose retains
every intermediate pair projection. In a truncated space,
:math:`S_{ij,kl} S_{kl,mn}` generally differs from :math:`S_{ij,mn}`.
Only strong doubles multiply the CC doubles residuals. The derivative
with respect to a weak CC input drives the MP2 adjoint instead.

Let :math:`M` denote the first PNO-LMP2 solution, :math:`L^L=2K^L-(K^L)^T`,
and :math:`g_s` twice the ordered-pair derivative of the CC Lagrangian
with respect to the small-space weak input, including its energy term.
With :math:`P=UU^T`, solve :math:`A_{II}^T Z=-B` with

.. math::

   B_{ij} = 2 (L^L - P L^L P) +
   \begin{cases}
       0 & ij\ \mathrm{strong},\\
       U g_s U^T & ij\ \mathrm{weak}.
   \end{cases}

The two Fock sums are self-adjoint in the ordered-pair metric. The solve
reuses the PNO-LMP2 overlap, denominator and DIIS code. The large left
doubles for asymmetric triples are :math:`Z + U\Lambda_s U^T` for strong
pairs and :math:`Z` for weak pairs, before the triples spin conversion.
This entails one additional large-space MP2 solve. The CC adjoint
releases its DIIS history and CC intermediates before that solve.

The two diagonal outer blocks can be eliminated analytically. For an
amplitude source scale, keep the energy integrals fixed. Write
:math:`b=A_{IC}t_C` and :math:`\dot t_C=-D_C^{-1}A_{CD}t_D`.
The derivatives reported as ``DLPNO LAMBDA SC-LMP2 RESPONSE`` and
``DLPNO LAMBDA DIPOLE RESPONSE`` are, respectively,

.. math::

   E_C + \tfrac12 Z:b + \tfrac12 \Lambda_s:(A_{sC}t_C),\qquad
   E_D + L_C:\dot t_C + \tfrac12 Z:(A_{IC}\dot t_C)
       + \tfrac12 \Lambda_s:(A_{sD}t_D + A_{sC}\dot t_C).

Here :math:`A_{sC}` and :math:`A_{sD}` are the two screened source
blocks entering the strong CC equations in the final PNO frame.
The first scale multiplies the entire screened-pair driving term,
including its dipole part. The second scales the distant driving term.
Both contractions use the upper triangle with the ordered-pair weights.
The ``DLPNO WEAK LAMBDA`` quantities separately isolate the projected
weak route at fixed strong MP2 amplitudes and fixed complements. None
of the derivatives is added to the energy.

Stationarity applies to the CCSD energy with fixed orbitals, domains,
ranks, and PNO projectors. In Lambda2-only mode singles are fixed as well.
It does not include orbital or projector response, changes in the pair
list, or derivatives of the perturbative triples correction. One-particle
density requests remain unsupported with this model.

**Triplet natural orbitals.** Let :math:`X` be the orthocanonical PAO
frame of triplet :math:`ijk` after linear-dependence removal. For each
pair :math:`p` in :math:`(ij,jk,ik)`, let :math:`P_p` denote its PNO
coefficients and :math:`B_p=P_p^T S_{p,ijk}X`. The triplet density is

.. math::

   D_{ijk} = \tfrac{1}{3}\sum_p B_p^T D_p B_p .

Repeated pairs contribute with their full multiplicity. Frequently used
pair densities are cached. When the sum of the three pair ranks is
smaller than the PAO rank, a thin QR factorization of
:math:`[B_{ij}^T\ B_{jk}^T\ B_{ik}^T]` gives a basis :math:`Q` containing
the range of the density. The smaller eigenproblem uses :math:`Q^T D_{ijk} Q`.
Its selected eigenvectors are lifted through :math:`XQ` and the Fock
matrix is diagonalized in the retained space. A zero cutoff, a required
null-space direction, or an unresolved selection boundary uses the full
PAO eigenproblem. The RO calculation uses the spin-traced density and
restores the explicit SOMO block after selecting external orbitals.

Before the Fock rotation, the accurate (T0) pass can retain natural
orbitals and their occupations. A nested iterative (T) space uses the
corresponding prefix with its own Fock rotation. A tighter cutoff or
a cache miss triggers a fresh density build. The optional Coulombic
TNO truncation correction still expands one leg in the original PAO
parent on the accurate pass. Both spectator indices remain in TNOs.

**Integrals and moments.** Local metric solves combine right-hand sides.
The pair and closed-shell triples builds can reuse inverse square roots
for identical ordered auxiliary lists. The symmetric block :math:`(Q|bc)`
stores :math:`n(n+1)/2` columns through the auxiliary contraction. Each
entry is copied to both virtual orders without a factor of two.
Pair lists supply the occupied neighbors of a triplet. The closed-shell
build evaluates each distinct occupied ordering once and contracts
the local occupied index using stacked projected pairs. The ordinary
and asymmetric energy moments include their spin sums before storage,
so subsequent energy evaluations need one dot product per moment.
The residual still uses the original numerator. Terminal iterative (T)
calculations release the fitting blocks after initialization. Higher-rank
methods retain them.

**Triples transformations.** The closed- and open-shell iterations use the
same transformation of a neighboring triplet into the current TNO basis.
After transforming the first and third virtual indices, each fixed
:math:`a` slice of :math:`T^{aJc}` is multiplied by the overlap
:math:`X_{bJ}`. This gives :math:`T^{abc}` directly and avoids two
permutations of the full tensor.

**In-place iterative (T) and (Q).** The occupied Fock terms in Jiang
Eq. 111, their spin-resolved counterparts, and the quadruples terms in
Algorithm 5, Eq. (62), couple blocks differing by one occupied index.
Assign each triplet or quadruplet a color

.. math::

   c_{ijk} = (i+j+k) \bmod n_{\rm occ}, \qquad
   c_{ijkl} = (i+j+k+l) \bmod n_{\rm occ}.

Here :math:`n_{\rm occ}` counts active occupied orbitals (active
:math:`\alpha` orbitals for ROHF). Permuting indices preserves the color,
whereas replacing :math:`k \to m` changes it since
:math:`0 < |m-k| < n_{\rm occ}`. The ROHF virtual Fock terms act within
each spin block. Threads can therefore update all blocks of one color
in place, completing Jiang Eq. 112 or the corresponding ROHF or (Q)
update before starting the next color.

This block Gauss--Seidel sweep stores one set of amplitudes in memory
or on disk. It saves one TNO cube per active ROHF spin triplet and one
rank-four QNO tensor per quadruplet compared with a two-generation
Jacobi sweep. The coupled CCSDTQ iterations use the resulting (Q) guess
and retain their own update scheme.

The optional domain and density caches use bounded fractions of the
memory setting and fall back to local construction. Different contraction
orders can affect the last digits. The sweep order can also affect which
blocks freeze at each iteration. To compare with Jacobi iterations, use
one thread and disable freezing with ``T_CUT_ITER = 0`` for (T) and
``T_CUT_ITER_Q = 0`` for (Q). Converge both energy and residuals tightly.

Open-Shell References and UHF-to-QRO Transformation
----------------------------------------------------

The same restricted open-shell solvers handle high-spin ``ROHF`` and
``UHF`` inputs. For ``REFERENCE UHF``, |PSIfour| first constructs a common set
of quasi-restricted orbitals (QROs). The frozen core, occupied orbitals and
projected virtual space all use this common basis.

.. list-table:: Available DLPNO energy methods
   :header-rows: 1

   * - Reference
     - HF orbitals
     - Brueckner orbitals
   * - RHF
     - CCSD, CCSD(T), CCSDT, CCSDT(Q), CCSDTQ
     - BCCD, BCCD(T), BCCD(T)_L, BCCDT, BCCDT(Q), BCCDTQ
   * - ROHF or UHF via QRO
     - CCSD, CCSD(T), CCSDT, CCSDT(Q), CCSDTQ
     - BCCD, BCCD(T), BCCD(T)_L, BCCDT, BCCDT(Q), BCCDTQ

The Lambda triples correction is also available with HF orbitals.
For example, use ``energy('dlpno-ccsd(t)_l')`` or ``energy('dlpno-bccd(t)_l')``.
Both rows also support (T0) for CCSD, and (Q0), (Q0)_L and (Q)_L
for CCSDT and BCCDT. The Lambda equations extend through triples.
The one-particle density remains restricted to RHF CCSD and BCCD.


The QRO construction follows Neese [Neese:2006:10213]_ and the open-shell
local-correlation formulation of Hansen, Liakos, and Neese
[Hansen:2011:214102]_.  Related restricted-orbital open-shell local-correlation
considerations are discussed by Szabó *et al.* [Szabo:2021:2886]_.  The
spin-resolved semicanonical and iterative triples corrections follow the
open-shell DLPNO-(T0/T) formulation of Guo *et al.* [Guo:2020:024116]_.

The spin-summed UHF density is diagonalized to obtain unrestricted natural
orbitals.  The first :math:`N_\beta` orbitals define the doubly occupied space,
the next :math:`N_\alpha-N_\beta` define the singly occupied space, and the
remainder define the external space.  These three spaces are separately
semicanonicalized with :math:`F^\beta`,
:math:`(F^\alpha+F^\beta)/2`, and :math:`F^\alpha`, respectively.  Rotations
between occupation classes are not permitted.

The resulting restricted high-spin determinant is not an optimized ROHF
determinant.  Therefore, occupied--virtual Fock elements and their singles
contributions are retained.  Its spin-resolved Fock matrices and determinant
energy are rebuilt from the QRO densities.  Energy variables follow

.. math::

   E_\text{DLPNO-CCSD}=E_\text{QRO reference}+E_\text{CCSD correlation}.

``SCF TOTAL ENERGY`` remains the energy of the input UHF calculation for
provenance. ``QRO REFERENCE ENERGY`` records the initial transformed determinant.
``CURRENT REFERENCE ENERGY`` follows the determinant used for correlation,
including any subsequent Brueckner rotations. A
broken-symmetry UHF singlet cannot be represented by this high-spin restricted
formalism and is rejected; a collapsed closed-shell UHF reference is allowed.

For open-shell pairs, both PNO selections include the external partners
of excitations into singly occupied orbitals (SOMOs). Appending the SOMOs
as beta virtuals after truncation alone would lose these partners. For two
distinct doubly occupied orbitals :math:`i,j`, let :math:`A_{aS}=(ia|jS)/D_{ij}^{aS}`
and :math:`B_{aS}=(ja|iS)/D_{ij}^{aS}`, with external orbital :math:`a`,
SOMO :math:`S` and the spin-averaged occupied and external energies in
:math:`D_{ij}^{aS}=f_{ii}+f_{jj}-\epsilon_a-f^\beta_{SS}`. The common
pair density gains :math:`AA^T+BB^T+(A-B)(A-B)^T`. Only :math:`BB^T` enters
for :math:`i=j` doubly occupied or :math:`j` singly occupied with :math:`i`
doubly occupied. Two SOMOs have no occupied beta spin orbital. This changes
the choice of PNOs without adding a separate MP2 energy term.

The ROHF triples solver retains the full alpha/beta virtual Fock action in
the common TNO basis. Its numerator and Fock contractions use BLAS without
changing the PNO/TNO thresholds or spin conventions. Reusable pair densities
for TNO construction are cached within a bounded part of the memory budget.
With ``DLPNO_TOGGLE_MEMORY true``, triples memory estimates include resident
orbital/amplitude data and initialization workspace; initialization may use
fewer threads when its larger per-worker buffers would exceed the budget.
Automatic disk selection moves W, V and the optional left moment to disk first. Only standalone
perturbative triples may then move T to disk. Each active spin triplet keeps a single amplitude record.
Triplets skipped by ``T_CUT_ITER`` retain their last amplitudes.
The ``DLPNO-ROCCSD: Compute R2``, ``RO TNO Transform``, ``RO LCCSD(T0)``, and
``RO LCCSD(T) Iterations`` timers distinguish the principal correlation stages.

This implementation was developed from published equations and native
|PSIfour| infrastructure.  No ORCA source code was used.

Lambda, Brueckner, and Property Calculations
--------------------------------------------

The Lambda equations and asymmetric triples correction described by Toth, Jiang,
and Schaefer [Toth:2026:7667]_ are available through
``energy('dlpno-ccsd(t)_l')``. The equivalent Psi4-style asymmetric-triples
spelling is ``energy('dlpno-ccsd(at)')``. Either call computes and publishes both
the ordinary DLPNO-CCSD(T) energy and the Lambda-based DLPNO-CCSD(T)\ :sub:`L`
energy. In contrast, ``energy('dlpno-ccsd(t)')`` performs only the ordinary
right-hand calculation and does not solve the Lambda equations.
At finite local cutoffs, the ordinary energy produced alongside an asymmetric
calculation shares the Lambda-compatible pair space and the union of ordinary
and asymmetric triplet screens, so it need not be bit-for-bit identical to a
standalone ordinary calculation.

For high-spin ROHF use the same spellings or ``energy('dlpno-bccd(t)_l')``
and ``energy('dlpno-bccd(at)')`` for optimized orbitals. To solve just the
left equations alongside CCSD or BCCD, set |dlpno__dlpno_do_lambda| to true.
``DLPNO LAMBDA1 MAX RMS`` and ``DLPNO LAMBDA2 MAX RMS`` give the final RO
residuals. The unrelaxed density remains limited to RHF.

The RO equations use the spatial spin blocks and singly occupied orbital
restrictions of the right solver. They conserve spin projection without
imposing a separate total-spin eigenfunction constraint. With ordered pairs
the stationary functional at fixed domains is

.. math::

   \mathcal L = E + \sum_{\sigma i} \lambda_i^\sigma \cdot R_i^\sigma
      + \sum_{ij}\left[\lambda_{ij}^{\alpha\beta}:R_{ij}^{\alpha\beta}
        + \tfrac14\sum_{\sigma}\lambda_{ij}^{\sigma\sigma}:R_{ij}^{\sigma\sigma}\right].

The transpose follows the original projection order, including the
semi-direct :math:`S(ij,kl)` path, and includes the derivative of the
occupied--virtual Fock energy. The two triples corrections use the same
right amplitudes and spatial permutations. For ``A-(T) CORRECTION ENERGY``
the energy moment uses :math:`\Lambda_1,\Lambda_2`, including the
:math:`F_{ia}\Lambda_2` terms. The iterative solver retains one extra left
moment per active spin triplet, which follows |dlpno__write_triples_intermediates|.
The Coulomb correction is reported separately as
``DLPNO ASYMMETRIC TNO TRUNCATION ERROR`` when requested.

With |dlpno__dlpno_schur| enabled the RO solver freezes the Level I MP2 inputs.
The triples step uses the first-order spin amplitudes for weak pairs and the
external MP2 complement. Only the retained strong-pair correction to the
left doubles is lifted. The RHF MP2 adjoint and screened-source diagnostics
above do not apply to ROHF.

For CCSD Lambda on RHF and ROHF Brueckner references, |dlpno__dlpno_brueckner_lambda1|
defaults to true. Set it to false to reproduce the Lambda2-only ansatz.
The output identifies the left amplitudes used in the solve. The Lambda2-only
path omits the Lambda1 intermediates and excludes the zero singles from DIIS.

The RHF Lambda intermediate table gives wall times and equation numbers from
[Toth:2026:7667]_. The Jiang column identifies the corresponding right-hand
CCSD intermediates. The iteration table reports the Lambda pseudoenergy and
the largest residual RMS over occupied orbitals and ordered pairs, respectively.

With |dlpno__low_memory_overlap| enabled, closed-shell CCSD and Lambda share
a semi-direct evaluation of :math:`S(ij,kl)`. Each worker transforms the
:math:`ij` side of the PAO overlap once over the union of the source PAO
domains. A single :math:`S(ij,kl)` block and its transpose then serve the
:math:`\alpha`, :math:`\beta` and virtual density contractions of
Eqs. 81, 87 and 90. Overlaps with a shared occupied index or a diagonal
source pair remain in memory. The singles residual sums over auxiliary
functions before the projection into the diagonal pair space (Eqs. 67–68).
No additional screening is applied.

Equation 57 reuses the Fock intermediate of Eq. 66. Contracting the singles
before forming the three-virtual integral avoids storing that integral.
The factors multiplying Lambda2 in Eqs. 106 and 107 are assembled once
from Eqs. 82, 83, 103 and 105. The solver releases its residual intermediates
before the density and asymmetric triples calculations.

The Lambda storage estimate covers the additional matrix data for the selected
amplitudes, intermediates, residuals, full DIIS history and the larger of the
DIIS packing and per-thread workspaces for overlaps, alpha and disk reads.
It excludes the resident CCSD
matrices, other transient allocations and library overhead. The disk-backed
three-index integrals selected by |dlpno__write_qia_pno| and
|dlpno__write_qab_pno| remain available through the final Lambda solve.

Set |dlpno__dlpno_tno_correction| to true to estimate the direct contribution
of discarded TNOs for surviving triplets. The estimate uses the accurate
semicanonical pass and leaves screening and iterative triples unchanged.
For each expanded virtual index the code subtracts the corresponding
retained-space contraction. Both energies use the same right triples
amplitude. The ordinary contraction uses the V moment and the asymmetric
contraction uses the Lambda moment, including occupied-virtual Fock terms.

With this option enabled, a closed-shell ``energy('dlpno-bccd(at)')`` or
``energy('dlpno-ccsd(at)')`` calculation reports two increments in hartree.
``DLPNO TNO TRUNCATION ERROR`` is included in the ordinary (T) energy and
``DLPNO ASYMMETRIC TNO TRUNCATION ERROR`` in the returned (AT) energy.
Subtract each increment from its own total to recover the corresponding
uncorrected energy in the same domains. The option also supports ordinary
ROHF triples. Higher-rank methods retain their separate TNO correction.

**Iterative CCSDT Lambda**

To solve for the left amplitudes on the converged RHF or ROHF CCSDT
reference, use a build with Einsums 2.0 and request

.. code-block:: python

   psi4.set_options({"dlpno_do_lambda": True})
   energy, wfn = psi4.energy("dlpno-ccsdt", return_wfn=True)

The same option works with ``dlpno-bccdt`` after orbital convergence.
The initial (T) calculation remains an ordinary right-hand calculation.
All three left ranks are active even on Brueckner orbitals.
The returned energy is the right-hand CCSDT energy.
The CCSDT solver does not provide a density matrix.

Extend the fixed-domain CCSD Lagrangian [Toth:2026:7667]_ with the
triples terms of [Jiang:2025:2386]_, Eqs. 80, 87--90 and 99--110.
Write :math:`L_r` for the multiplier including its metric weight.
With :math:`R_3=W+V` and :math:`\Delta R_r=R_r^{\rm CCSDT}-R_r^{\rm CCSD}`,
the additional equations are

.. math::

   \begin{aligned}
   \Delta\mathcal L &= L_1\cdot\Delta R_1 + L_2:\Delta R_2 + L_3:R_3, \\
   \Delta Z_1 &= (\partial_1\Delta R_2)^T L_2 + (\partial_1 R_3)^T L_3, \\
   \Delta Z_2 &= (\partial_2 R_3)^T L_3, \\
   Z_3 &= (\partial_3\Delta R_1)^T L_1 + (\partial_3\Delta R_2)^T L_2
            + (\partial_3 R_3)^T L_3 .
   \end{aligned}

Here :math:`\partial_r=\partial/\partial T_r`. The singles correction
depends only on triples. The doubles correction also depends on singles
through the dressed occupied--virtual Fock, OVVV and OOOV blocks.
Both factors of :math:`T_2\rho` contribute to the doubles derivative.
The implementation contracts the derivatives of :math:`\rho` and
:math:`\chi` with local densities, following the factorization in
D. A. Matthews, University of Texas at Austin Ph.D. dissertation (2014),
Appendix B, Eqs. B.1--B.5. It reverses each projection in place in the
contraction sequence, since products of truncated overlaps need not
equal direct overlaps.

RHF uses ordered pairs with weight 1/2 and the same redundant-triples
projection as the right equations. ROHF uses the spatial AAA, AAB, BBA
and BBB blocks with the right-hand SOMO restrictions. The stored unique
triplet duals absorb weights 1/6 for AAA and BBB or 1/2 for AAB and BBA.
For both references, :math:`\Lambda_3` and its DIIS residual use the
same metric as the right-hand triples. In RHF a repeated occupied index
additionally restricts the dual to the symmetric subspace of the two
corresponding virtual slots. The adjoint accumulates contributions from
neighboring domains into dense residuals before packing them. The peak
memory estimate includes these temporary blocks.
Disk DIIS divides the combined vector into bounded chunks. Its storage still
grows with the total number of retained triples elements. The separately
printed Lambda3 estimate excludes thread-local workspaces, DIIS packing
and the resident right-hand solution. Domain selection, discarded spaces
and the external Schur Level I amplitudes remain fixed.

The largest block RMS at each rank is available as
``DLPNO LAMBDA1 MAX RMS``, ``DLPNO LAMBDA2 MAX RMS`` and
``DLPNO LAMBDA3 MAX RMS``. All must satisfy |dlpno__r_convergence|.
The change in ``DLPNO CCSDT LAMBDA PSEUDOENERGY`` must also satisfy
|dlpno__e_convergence|. This diagnostic is excluded from the total energy.

**Asymmetric perturbative quadruples**

Use ``energy('dlpno-ccsdt(q)_l')`` or ``energy('dlpno-bccdt(q)_l')``
with RHF or ROHF. These names request the coupled CCSDT Lambda solve
automatically. The BCCDT variant first converges its orbitals and then
solves all three left ranks once. The corresponding ``(q0)_l`` names select
semicanonical quadruples. Ordinary ``(q)`` and ``(q0)`` retain their
right-amplitude energy contractions.

D. A. Matthews, *Non-orthogonal Spin-adaptation and Application to Coupled
Cluster up to Quadruple Excitations* (UT Austin, 2014), Sec. 3.3,
Eqs. (3.61)--(3.68), gives the two moments. Retaining the converged
left state in Eq. (3.61) gives

.. math::

   \begin{aligned}
   \Gamma_4 &= Q_4 [ V (T_3 + \tfrac12 T_2^2) ]_C |0\rangle, \\
   F_4 T_4^{(C)} &= -\Gamma_4, \\
   \Delta E_{(Q)_\Lambda} &=
       \langle 0| [\Lambda_2 V + \Lambda_3 (F_{ov}+V)] T_4^{(C)} |0\rangle .
   \end{aligned}

Here :math:`F_4` is the virtual-minus-occupied Fock operator in the retained
quadruples space. The diagonal approximation gives :math:`(Q0)_\Lambda`.
The iterative correction includes the same local Fock couplings as (Q).
The :math:`F_{ov}` term uses the bare occupied--virtual block, also on
Brueckner orbitals. A one- or two-body operator cannot connect a quadruple
directly to a single. Thus :math:`\Lambda_1` enters through the coupled
solve only.

The right amplitudes build the QNOs and :math:`\Gamma_4`. The energy
uses the existing (Q) contractions with different inputs. For RHF,
replace :math:`2T_2-T_2^t` by :math:`\Lambda_2/2`. For each sorted
occupied triplet the solver stores a dual :math:`L_{ijk}`. The input
to the spin-summed energy contractions is

.. math::

   \ell_{ijk} = \tfrac12 S_3^+
   (1 + \delta_{ij} P_{ab} + \delta_{jk} P_{bc}) L_{ijk}, \qquad
   S_3^+ = \tfrac14 I - \tfrac1{12}(P_{abc}+P_{acb}).

The last two permutations are three-cycles. Summing equivalent columns
removes the antisymmetric part of the dual for a repeated occupied index.
For ROHF, the AA, AB and BB doubles enter directly. Multiply the stored
AAA and BBB triples by six and AAB and BBA by two to undo the included
virtual permutation factors. The five spatial quadruples templates retain
their usual spin restrictions. Both implementations keep one extra triples
tensor per active block and reuse the existing projected doubles cache.
There is no left quadruples tensor.

The pair classification sets the active list. Asymmetric energies rank its members.
Add the screened contribution to the tight surviving (Q0) energy, then add
the difference between iterative and semicanonical energies evaluated in
the same iteration domains. With Schur Level I the external pair component
remains at MP2 level. The correction is reported as ``(Q)_L CORRECTION ENERGY``
or ``(Q0)_L CORRECTION ENERGY``. Add it once to ``CCSDT TOTAL ENERGY`` in
the same orbitals to reproduce ``CURRENT ENERGY``.

**Brueckner orbital references**

The orbital reference is selected independently of the final energy with
|dlpno__dlpno_reference_orbitals|: ``HF`` (default), ``BCCD``, ``BCCDT``, or
``BCCDTQ``. Each Brueckner macroiteration fully converges CCSD, CCSDT, or
CCSDTQ, respectively, and uses the singles from that rank to update the
orbitals. In particular, BCCDT drives the **CCSDT** singles to zero; it does
not stop at a CCSD orbital optimization.

.. list-table:: Brueckner method names
   :header-rows: 1

   * - Energy call
     - Orbital optimization
     - Final energy
   * - ``dlpno-bccd``
     - BCCD
     - CCSD
   * - ``dlpno-bccd(t)``
     - BCCD
     - CCSD(T)
   * - ``dlpno-bccd(t)_l`` or ``dlpno-bccd(at)``
     - BCCD
     - CCSD(T)\ :sub:`L`
   * - ``dlpno-bccdt``
     - BCCDT
     - CCSDT
   * - ``dlpno-bccdt(q)`` (or ``dlpno-bccdt(q0)``)
     - BCCDT
     - CCSDT(Q) (or CCSDT(Q0))
   * - ``dlpno-bccdt(q)_l`` (or ``dlpno-bccdt(q0)_l``)
     - BCCDT
     - CCSDT(Q)\ :sub:`L` (or CCSDT(Q0)\ :sub:`L`)
   * - ``dlpno-bccdtq``
     - BCCDTQ
     - CCSDTQ

These names automatically select the listed orbital level. An explicitly
selected, incompatible Brueckner level raises an error. The legacy
``DLPNO_BRUECKNER_ORBS true`` switch selects BCCD when the reference-orbital
option remains ``HF``.

The final energy must include at least the **iterative** excitation rank used
to optimize the orbitals. CCSD(T) on BCCDT orbitals and CCSDT(Q) on BCCDTQ
orbitals are therefore rejected. Higher energies on lower-rank Brueckner
orbitals are supported, for example::

   set reference rhf
   set dlpno_reference_orbitals bccdt
   energy('dlpno-ccsdtq')

The final higher-rank amplitudes are solved in the converged BCCDT orbitals;
their singles are allowed to be nonzero. Each orbital macroiteration stops
at the selected reference rank. Once that rank's Brueckner condition is
satisfied, the remaining stages run once, in order, with the orbitals fixed:

.. list-table:: Execution of ``energy('dlpno-ccsdtq')``
   :header-rows: 1

   * - ``DLPNO_REFERENCE_ORBITALS``
     - Orbital optimization
     - Stages after orbital convergence
   * - ``BCCD``
     - Converge CCSD singles to zero
     - CCSD(T), CCSDT, CCSDT(Q), CCSDTQ
   * - ``BCCDT``
     - Converge CCSDT singles to zero
     - CCSDT(Q), CCSDTQ
   * - ``BCCDTQ``
     - Converge CCSDTQ singles to zero
     - None; the final inner solve is the requested result

The same rule applies when the requested final energy stops earlier. For
example, BCCD(T) adds (T) only after BCCD converges, and BCCDT(Q) adds (Q)
only after BCCDT converges. BCCDT and BCCDTQ macroiterations still perform
the lower-rank stages needed to initialize their full T3/T4 solves. No
additional higher-rank calculation is performed in the initial HF orbitals.

The correlation energy retains
:math:`2\sum_{ia} f_{ia}t_i^a` for RHF, and
:math:`\sum_{\sigma ia} f^\sigma_{ia}t^{a\sigma}_{i\sigma}` for ROHF.
Bare occupied--virtual Fock terms are also retained in the full triples and
quadruples residual intermediates. The perturbative quadruples correction
includes the non-HF left-moment contraction
:math:`\langle 0|T_3^\dagger F_{ov}T_4|0\rangle`, in addition to the
existing two-electron contractions. This uses the same leading quadruples
moment and local-space approximations as the HF-orbital implementation.
The asymmetric variant uses :math:`\Lambda_3` in place of :math:`T_3^\dagger`
in this contraction.

The optimizer transports residuals into a fixed orbital frame and uses
trust-limited steps and optional DIIS. Localized occupied orbitals are aligned
between macroiterations by subspace transport, maximum overlap, and phase
matching. Inner amplitude equations are fully converged before an orbital
residual is evaluated. Remove the obsolete ``DLPNO_BRUECKNER_N_MICRO_ITER``
from older inputs. It has no replacement.

Energies of stages needed by the initial orbital macroiteration are
retained in variables beginning with ``INITIAL DLPNO-``.
For BCCD orbitals this includes CCSD, but not CCSD(T) or higher stages.
Ordinary method energy variables describe the current orbital frame; for
example, the final ``CCSD(T) TOTAL ENERGY`` on BCCD orbitals equals
``BCCD(T) TOTAL ENERGY``. ``SCF TOTAL ENERGY`` remains the input SCF energy;
``CURRENT REFERENCE ENERGY`` and ``BRUECKNER REFERENCE ENERGY`` contain the
rotated determinant energy. ``BRUECKNER REFERENCE RANK``,
``BRUECKNER ITERATIONS``, and ``BRUECKNER ORBITAL RESIDUAL MAX`` describe the
converged orbital optimization, including when a higher-rank energy follows.

Orbital steps and final stability
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

|dlpno__dlpno_brueckner_step| controls the direction in every Brueckner
macroiteration. It has no effect on an HF orbital reference.

* ``FIRST_ORDER`` uses the spatial singles :math:`x_i` in the diagonal pair
  :math:`ii`. For RHF, :math:`x_i=t_i`.
* ``SECOND_ORDER`` adds one projected doubles contraction on every update.
* ``AUTO`` (default) adds it on the first step, after a localization reset,
  when the maximum singles residual falls by at most half or grows, and
  below ten times the orbital tolerance. If the residual grows after a
  corrected direction, the next direction is first order.

Max-residual growth clears the mixing and DIIS history. Pulay errors and
the stopping test always use uncorrected singles. The step choice precedes
damping, mixing, DIIS and the rotation limit. ``BRUECKNER SECOND ORDER STEPS``
counts corrected directions before extrapolation.

For the overlap :math:`S_{ij,ii}=X_{ij}^T S^{\rm PAO}_{[ij],[ii]} X_{ii}`,
the RHF corrected direction is

.. math::

   y_i=x_i+\sum_{j\in\mathcal P(i)} S_{ij,ii}^T
   (2T_{ij}-T_{ij}^T)S_{ij,jj}x_j.

The sum includes stored weak-pair amplitudes. This is the first inverse-series
correction based on the fixed-wavefunction determinant overlap in A. G. Taube,
*Developments in Coupled-Cluster Theory Gradients and Potential Energy
Surfaces* (University of Florida, 2008), Eqs. 3-64 and 3-65. The identity in
spin-orbital coordinates is :math:`\delta_{ij}\delta_{ab}`. The curvature
preconditions the orbital iteration without an additional CC solve.

Every converged Brueckner reference, including ``FIRST_ORDER``, receives one
matrix-free stability analysis before subsequent correlation stages. A
deterministic Lanczos probe estimates the largest curvature of the normalized
overlap in the diagonal PNO rotation space. It subtracts the identity from
the largest Ritz value of the spin-adapted action. For ROHF the action also
includes the restricted stationary terms below. This diagnostic leaves the
orbitals unchanged. Positive curvature indicates an instability in the model.
A negative estimate cannot exclude unsampled directions or diagnose the
relaxed energy Hessian. Near-zero or unresolved estimates are inconclusive.

``BRUECKNER STABILITY DIMENSION`` counts independent rotations. For nonempty
spaces the solver reports ``BRUECKNER STABILITY MAX CURVATURE``,
``BRUECKNER STABILITY RESIDUAL``, ``BRUECKNER STABILITY ITERATIONS`` and
``BRUECKNER STABILITY CONVERGED``. The last variable indicates whether
the Ritz residual reached :math:`10^{-7}` in at most 96 steps. It does
not assert that the solution is stable.

ROHF Brueckner Orbitals
~~~~~~~~~~~~~~~~~~~~~~

ROHF supports ``dlpno-bccd`` and ``dlpno-bccd(t)`` (or the corresponding
CCSD/(T) calls with ``DLPNO_REFERENCE_ORBITALS BCCD``). The spatial orbitals
remain identical for both spins. With DOCC indices :math:`i`, SOMO indices
:math:`w`, and external virtual indices :math:`a`, the first-order physical angles are

.. math::

   x_{ia}=\tfrac12(t^{a\alpha}_{i\alpha}+t^{a\beta}_{i\beta}),
   \qquad x_{iw}=t^{w\beta}_{i\beta},
   \qquad x_{wa}=t^{a\alpha}_{w\alpha}.

Let :math:`P` expand each angle into its allowed spin rows. The metric
:math:`M=P^T P` has weights :math:`(2,1,1)` in these sectors. The ROHF
correction uses the same pair projections as RHF with

.. math::

   y_i=x_i+M_i^{-1}\sum_{j\in\mathcal P(i)} S_{ij,ii}^T
   [T_{ij}^{\alpha\alpha}+T_{ij}^{\alpha\beta}+
   (T_{ji}^{\alpha\beta})^T+T_{ij}^{\beta\beta}]S_{ij,jj}x_j.

The same-spin blocks include exchange and are averaged with the transpose
of the reverse ordered block. Stability uses metric-normalized coordinates.
At restricted stationarity :math:`u_i=(t_i^\beta-t_i^\alpha)/2` can survive
in the external space. The projected curvature includes disconnected
exchange :math:`-u_j^a u_i^b` for retained doubly occupied pairs and the
mixed block :math:`G_{iw,va}=\delta_{wv}u_i^a` and its transpose for SOMOs
:math:`w,v`. These terms enter only the diagnostic.

The sign convention follows the supplied ``roccsd.py`` pilot:
:math:`C_{new}=C\exp(\kappa)^T`, with :math:`\kappa_{qp}=-\kappa_{pq}`.
Each physical SOMO occurs once. The historical :math:`1/\sqrt{2}` weights
on semi-internal singles apply only to the convergence diagnostic.
Alpha and beta Fock
matrices and the determinant energy are rebuilt from the rotated densities.
Localization and occupied canonicalization act separately in the DOCC and
SOMO subspaces.

Convergence requires the maximum absolute DOCC--virtual **spin sum** and
both weighted SOMO blocks to satisfy ``BRUECKNER_ORBS_R_CONVERGENCE``. These
are published as ``BRUECKNER MAX SPIN-SUM SINGLES``,
``BRUECKNER MAX DOCC-SOMO SINGLES``, and
``BRUECKNER MAX SOMO-VIRTUAL SINGLES``. The spin difference is retained;
individual alpha and beta singles need not vanish. For ``dlpno-bccdt`` and
``dlpno-bccdt(q)`` the same rotation uses singles from the iterative CCSDT
solve at each macroiteration. The (Q) correction is evaluated once after
orbital convergence. For ``dlpno-bccdtq`` the solver converges all four
amplitude ranks at each orbital step. The rotation uses the singles
from this coupled solution. For a single CCSDTQ evaluation after
BCCDT orbital optimization, use ``dlpno-ccsdtq`` with
``DLPNO_REFERENCE_ORBITALS BCCDT``.

Orbital Localization
~~~~~~~~~~~~~~~~~~~~

DLPNO defaults to Fock-weighted Mulliken Pipek--Mezey localization
(``DLPNO_LOCAL_ORBITALS PIPEK_MEZEY``). Other choices are ``BOYS``,
``PIPEK_MEZEY_MBIS``, ``IBO``, and ``ER``. The ER implementation uses THC
integrals. Before adding the Fock term, Boys, generalized Pipek--Mezey
and IBO maximize

.. math::

   f(U) = \sum_{Kp} [(U^T A^K U)_{pp}]^\zeta

with orbital rotations restricted to the requested ranges. Near a
maximum the objective gain is quadratic in the rotation angle, while
the gradient is first order. Subtracting two nearly equal objectives
can therefore give zero while the gradient still exceeds
``LOCAL_GRADIENT_CONVERGENCE``. The Jacobi sweep evaluates the gain
directly for both powers. For a numerically flat pair it preserves the
input orientation, including a frame transported between Brueckner steps.

With ``LOCAL_USE_AUGMENTED_HESSIAN`` enabled, all four functionals use
a matrix-free Davidson solve beginning at ``LOCAL_AH_START``. For a
skew-symmetric direction :math:`K`, the response of each symmetric
operator is :math:`\delta A = AK-KA = AK+(AK)^T`. Differentiating the
gradient and including the orbital-frame connection gives the symmetric
Hessian product. The Jacobi pair curvatures supply its diagonal for
preconditioning. ER differentiates the THC contractions using
:math:`(Z+Z^T)/2`. The antisymmetric part cancels from the ER objective
and must also cancel from its derivatives.

For :math:`r` independent rotations and a Davidson subspace of size
:math:`m`, the trial vectors and their products require :math:`O(mr)`
storage and the projected matrix requires :math:`O(m^2)`. No
:math:`r\times r` Hessian is stored. ``LOCAL_AH_MAX_SUBSPACE`` (default
40 in DLPNO, minimum 2) bounds the subspace. ``LOCAL_AH_MAX_ROTATIONS`` is
deprecated and accepted for input compatibility only.

A small relative objective change alone does not establish convergence.
The maximum gradient must also pass its threshold. Boys, PM and IBO
additionally check the largest pair gain. Once AH is active, a
stationary point must pass a separate largest-curvature check using
``LOCAL_SADDLE_TOLERANCE``. An unfinished stability solve restarts
from its best Ritz vector. A positive curvature above tolerance gives
a direction for leaving a saddle.

**Singly occupied orbitals.** ``DLPNO_SOMO_ORBITALS`` selects the SOMO
frame independently of the doubly occupied orbitals. With fewer than
two SOMOs there is no rotation. ROHF and UHF-derived QRO calculations
use the same SOMOs for occupied alpha and virtual beta orbitals.

* ``LOCALIZED`` (default) applies ``DLPNO_LOCAL_ORBITALS`` separately to
  each occupation class, preserving the original algorithm.
* ``SEMICANONICAL`` diagonalizes the SOMO block of
  :math:`(F^\alpha + F^\beta)/2`, following the spin average used in the
  QRO construction of Hansen, Liakos and Neese (doi:10.1063/1.3663855).
* ``FOCK_ALPHA`` diagonalizes the occupied alpha SOMO block alone.
* ``AUTO`` starts from the spin-average frame and tries Boys or PM
  localization. This experimental rule accepts the rotation when the
  spatial objective increases by more than ``LOCAL_CONVERGENCE`` and
  the largest absolute off-diagonal alpha SOMO coupling either stays
  below ``F_CUT_T`` or does not increase. The output reports both
  couplings and the choice. This test does not bound domain sizes or
  guarantee fewer iterations. Use a fixed mode to avoid switches along
  a potential energy curve.

**Fock weighting and diffuse orbitals.** For Boys, Mulliken PM and
MBIS-PM, ``DLPNO_LOCAL_FOCK_WEIGHT`` defaults to 1.0. Set it to zero for
unweighted localization. IBO and ER automatically use zero and reject
an explicit nonzero weight. To reproduce the previous DLPNO settings,
select ``BOYS``, set the weight to zero and set ``LOCAL_AH_MAX_SUBSPACE``
to 20.

For a weight :math:`\lambda \ge 0`, the objective in each occupation class is

.. math::

   P = \sum_i h(p_i) + \frac{\lambda}{n_s}
       \sum_{\sigma i} (f^\sigma_{ii}-\bar f^\sigma)^2,
   \qquad p_i = \sum_A (Q^A_{ii})^2.

Here :math:`h(p)=p` by default. Boys uses Cartesian position operators in
place of the populations. The weight has units of :math:`E_h^{-2}` for PM
and :math:`a_0^2 E_h^{-2}` for Boys. Doubly occupied open-shell blocks
average the squared terms over both spins. RHF and localized SOMO blocks
use alpha alone. Subtracting the block mean changes only a constant.
Each spin adds one scaled operator to the quadratic solver. See Subotnik
and Head-Gordon, Eqs. (1) and (2), doi:10.1063/1.1834911, for the Boys
functional. Tibor Győri suggested its extension to PM.

For either PM partition, ``DLPNO_LOCAL_PM_INVERSE_POWER`` (default zero) set to
:math:`m>1` replaces :math:`h(p)` by :math:`-p^{-m}`. This emphasizes
orbitals with small population scores. Győri's inverse-PM proposal
adapts the outlier penalty of Jansík et al. (doi:10.1063/1.3590361),
who raised spatial variances to a power. The Fock penalty stays outside
the inverse power. A safeguarded Jacobi step evaluates the actual gain
from pairwise scalar products. The Hessian product adds the response
of :math:`h'(p_i)` with two orbital-length work vectors. Keep the
augmented Hessian enabled, since Jacobi sweeps alone can converge very
slowly for diffuse orbitals. Neither option changes the gradient target.
The following values illustrate a combined PM calculation::

   set {
       dlpno_local_orbitals          pipek_mezey
       dlpno_somo_orbitals           semicanonical
       dlpno_local_fock_weight       1.0
       dlpno_local_pm_inverse_power  2.0
   }

Exporting Orbitals for Visualization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set |dlpno__dlpno_write_orbitals| to ``true`` to write the final orbitals as
AO coefficients in Molden format, for example::

   set dlpno_write_orbitals true
   energy('dlpno-bccd(t)')

The option defaults to ``false`` and also works with DLPNO-MP2. Export takes
place once, after all requested energy stages and any Brueckner optimization
have finished. Each file contains the molecular geometry, the **orbital**
basis (not an auxiliary fitting basis), and the coefficients needed to load
it directly in `vibemol <https://vibemol.org/>`_.

.. list-table:: Files in ``dlpno_info``
   :header-rows: 1
   :widths: 35 65

   * - File
     - Contents
   * - ``LMO/lmo.molden``
     - All active occupied LMOs, in the order used to index pairs and tuples.
   * - ``PNO/pno_i_j.molden``
     - Retained semicanonical PNOs for pair :math:`ij`; identical :math:`ji` sets are omitted.
   * - ``TNO/tno_i_j_k.molden``
     - Retained TNOs for triplet :math:`ijk`, when a triples stage is evaluated.
   * - ``QNO/qno_i_j_k_l.molden``
     - Retained QNOs for quadruplet :math:`ijkl`, when a quadruples stage is evaluated.
   * - ``Brueckner/brueckner.molden``
     - Final optimized MOs, including frozen occupied, active occupied, and virtual orbitals.
   * - ``index.tsv``
     - List of exported files and the number of orbitals in each file.

Indices in filenames start at **1** and refer to columns of ``LMO/lmo.molden``;
frozen occupied orbitals are excluded from this indexing. The files preserve
the solver's column order for local orbitals. The Brueckner file
semicanonicalizes the doubly occupied, singly occupied, and virtual
blocks separately without changing the returned wavefunction. Only
spaces retained by the final screening and
truncation are exported, including the weak-pair spaces still stored by the
solver. No spaces are constructed for screened-out tuples just for plotting.
For ROHF, PNO/TNO/QNO files include the appended SOMOs used as beta virtuals;
oriented ROHF triplets retain their individual filenames. Each ROHF spatial
quadruplet has one QNO file for all its spin cases. RHF permutation
duplicates are omitted.

These are the semicanonical orbital sets used by the calculation, after
natural-orbital truncation. Their Molden ``Occup`` entries are zero placeholders,
**not** natural occupation numbers. LMO and Brueckner files instead use spatial
occupations 2, 1, or 0, with one ``Alpha`` record per spatial orbital. ``Ene``
entries contain semicanonical energies for PNOs, RHF TNOs/QNOs, and
Brueckner MOs. The Brueckner blocks use :math:`F^\beta`,
:math:`(F^\alpha + F^\beta)/2`, and :math:`F^\alpha`, respectively.
LMOs and ROHF TNOs/QNOs use diagonal expectations of the spin-averaged Fock
matrix. Thus, the local-space files describe
orbitals for visualization, not a density matrix or a restart wavefunction.

The first export uses ``dlpno_info`` in the current working directory. If that
directory already exists, the next export uses ``dlpno_info/run_2``, then
``run_3``, and so on, each with the same subdirectory layout. The exact path is
printed in the output. Previous results are preserved, and files from separate
calculations are never mixed. Only subdirectories with available orbitals are
created.

Both pure and Cartesian orbital bases are supported through G shells, with
Molden AO ordering and normalization. Higher angular momenta are rejected
before the DLPNO calculation when export is requested because vibemol's Molden
reader does not support them. The vibemol version inspected for this exporter
(October 2026) imports G-shell metadata but its orbital-grid evaluator supports
only S through F; G-shell files require a viewer with G-shell rendering support.
The files use standard Molden coefficients, without viewer-specific rescaling.
The inspected vibemol grid evaluator also appears to omit primitive and angular
normalization factors; import compatibility alone does not establish quantitative
agreement of plotted orbital amplitudes. This is a viewer-side limitation rather
than a change to the exported AO coefficients.
Writing every local space can produce many files and substantial disk output;
files are streamed one domain at a time.

One-Electron Properties
~~~~~~~~~~~~~~~~~~~~~~~

One-electron properties are requested through the standard properties driver,
for example::

   properties('dlpno-ccsd', properties=['dipole'])

The correlated AO one-particle density is assembled only for such a property
request and is then passed to :ref:`OEProp <sec:oeprop>`. Dipole and quadrupole
properties are available for both ``dlpno-ccsd`` and ``dlpno-bccd``. Thus, plain
energy calculations do not pay the time or memory cost of the Lambda equations
or correlated density.

PNO Convergence Settings
------------------------

Here we present a table of the PNO convergence settings, parameters, and recommended use cases. Most of these parameters and
settings are similar to what is found in ORCA, with two added parameters (|dlpno__t_cut_trace| and |dlpno__t_cut_energy|) to
increase the robustness of the PNO space. These added parameters truncate by percent recovery of the total occupation number,
as well as the percentage energy recovery of the PNOs compared to the non-truncated basis.

.. _`table:pno_convergence`:

.. table:: PNO convergence levels given in |Psifour|

   +--------------------------+------------+-------------+--------------+----------+-----------+----------------+-------------+---------------------------+
   | |dlpno__pno_convergence| | T_CUT_PNO  | T_CUT_TRACE | T_CUT_ENERGY | T_CUT_DO | T_CUT_MKN | T_CUT_MKN_DIAG | T_CUT_PAIRS | Recommended Applications  |
   +==========================+============+=============+==============+==========+===========+================+=============+===========================+
   | Loose                    | 1.0e-6     | 0.9         | 0.9          | 2e-2     | 1e-3      | 1e-3           | 5e-4        | High-throughput screening |
   +--------------------------+------------+-------------+--------------+----------+-----------+----------------+-------------+---------------------------+
   | Normal                   | 3.33e-7    | 0.99        | 0.99         | 1e-2     | 1e-3      | 1e-4           | 3.33e-5     | Thermochemistry           |
   +--------------------------+------------+-------------+--------------+----------+-----------+----------------+-------------+---------------------------+
   | Tight                    | 1.0e-7     | 0.999       | 0.997        | 5e-3     | 1e-4      | 1e-6           | 1e-5        | Non-covalent Interactions |
   +--------------------------+------------+-------------+--------------+----------+-----------+----------------+-------------+---------------------------+
   | Very_Tight               | 1.0e-8     | 0.999       | 0.997        | 5e-3     | 1e-4      | 1e-6           | 1e-6        | Benchmarking, Focal Point |
   +--------------------------+------------+-------------+--------------+----------+-----------+----------------+-------------+---------------------------+
   | Glacier                  | 1.0e-10    | 0.9999      | 0.999        | 1e-4     | 1e-5      | 1e-5           | 1e-8        | Convergence checks        |
   +--------------------------+------------+-------------+--------------+----------+-----------+----------------+-------------+---------------------------+

The same presets apply from DLPNO-CCSD through DLPNO-CCSDTQ.

The following thresholds control the initial pair and MP2 selections
within those coupled-cluster methods. Standalone DLPNO-MP2 uses its own
presets for pair and PNO selection, with the same Mulliken cutoffs in its
single fitting pass. Normal is the default convergence level.

.. csv-table:: Coupled-cluster pair screening and initial PNO selection
   :header: "Tier", "T_CUT_PRE", "T_CUT_PAIRS_MP2", "T_CUT_PNO_MP2", "T_CUT_TRACE_MP2", "T_CUT_ENERGY_MP2"

   Loose, 1e-7, 1e-6, 1e-8, 0.99, 0.99
   Normal, 1e-7, 1e-6, 1e-9, 0.999, 0.997
   Tight, 1e-8, 1e-6, 1e-10, 0.9999, 0.999
   Very_Tight, 1e-9, 1e-7, 1e-12, 0.9999, 0.999
   Glacier, 1e-9, 1e-9, 1e-12, 0.9999, 0.9995

An explicit |dlpno__t_cut_pairs| caps the preset |dlpno__t_cut_pre|
at one percent of the supplied pair threshold. An explicit
|dlpno__t_cut_pre| takes precedence. Brueckner optimization uses the same
preset and explicit overrides as the corresponding coupled-cluster
calculation throughout the orbital iterations.

Iteration controls and Pulay storage
-------------------------------------

RHF and spin-adapted ROHF use dense doubles for contractions. In-core
and disk Pulay histories automatically use independent doubles coordinates.
Both solution and error carry the square root of the multiplicity, preserving
the relative weight of all ranks. RHF uses one orientation per distinct
pair and the upper triangle of a diagonal pair. AA and BB use distinct
occupied pairs and strict virtual triangles. Each allowed AB rectangle
is independent. The same checks run separately for the left equations.
Blocks violating symmetry stay dense. A layout change restarts the history.
The memory estimates allow for dense fallback.

CCSD defaults to simultaneous singles and doubles. With no new ratios,
CCSDT and CCSDTQ retain the high-rank step first and three SD passes.
Specifying a right-hand ratio requests the full step last in the affected
higher-rank stages, following `Matthews and Stanton (2015)
<https://doi.org/10.1063/1.4936241>`_ and `Matthews (2020), Sec. 2.4
<https://doi.org/10.1080/00268976.2020.1757774>`_. Eric Fowler (Georgia Tech)
suggested three singles updates per doubles update in discussion with
Andy Jiang. For example, to test nested updates and SD-only DIIS::

   set {
       dlpno_t1_per_t2 3
       dlpno_t2_per_t3 3
       dlpno_t3_per_t4 2
       dlpno_diis_max_rank 2
   }

Counts include the parent step. This example gives 3 singles per doubles
update, 9 singles and 3 doubles per CCSDT cycle, and 18 singles, 6 doubles,
2 triples and 1 quadruples per CCSDTQ cycle. Only the complete cycle enters
DIIS. The last singles dressing also feeds the doubles residual. Each
changed singles vector requires fresh dressing. The bare triples
contribution to singles (Jiang Eq. 80) and quadruples contribution to
doubles (Eq. 93) are refreshed after extrapolation and parent updates.

* |dlpno__dlpno_t2_per_t3| overrides both legacy stage counts. Otherwise
  each stage uses its own CCSDT or CCSDTQ microiteration count and existing
  aliases. |dlpno__dlpno_t1_per_t2| and |dlpno__dlpno_t3_per_t4| default to one.
* |dlpno__dlpno_lambda1_per_lambda2| and |dlpno__dlpno_lambda2_per_lambda3|
  inherit the corresponding right ratios. The left solver seeds its triples
  sources and checks all ranks on the first pass. Spin-integrated and
  transposed residuals can still require a joint adjoint build on a
  singles-only update. Lambda2-only Brueckner solves skip singles.
* |dlpno__dlpno_diis_max_rank| (2 to 4) and |dlpno__dlpno_lambda_diis_max_rank|
  (2 or 3) default to 4 and 3. They limit extrapolation only.
  Setting |dlpno__extrapolate_t4| to false still excludes quadruples.
* |dlpno__dlpno_dynamic_damping| and |dlpno__dlpno_lambda_dynamic_damping|
  are experimental and default to false. The first controls the right-hand
  solve and the second controls the adjoint. Both work with RHF and ROHF.

Dynamic damping
^^^^^^^^^^^^^^^

Each solver monitors its highest iterative rank before DIIS. Following
`Matthews (2020) <https://doi.org/10.1080/00268976.2020.1757774>`_,
Eqs. (20)–(26), the secant slope :math:`m` compares successive changes in
the undamped Jacobi output with changes in the input. For :math:`m<0`,
the update retains a fraction :math:`m/(m-1)` of the old amplitudes.
The first step, an unresolved input difference, or a nonnegative slope
gives zero dynamic damping. Residual equations and convergence thresholds
are unchanged.

* CCSDT uses one signed partial energy for all triples, including the
  singles, disconnected singles product and doubles terms in Eq. (27).
* CCSDTQ uses one partial energy for all quadruples. Eqs. (28)–(30)
  include both direct quadruples feedback into doubles and feedback
  through the preconditioned triples source into singles and doubles.
  Both right-hand solvers replace the highest-rank RMS damping rule
  when dynamic damping is enabled.
* Lambda-CCSDT uses the pseudoenergy of Eq. (31), including the
  :math:`\Lambda_2 V_N T_3` contribution to the singles source. The
  trial requires one packed triples increment and a second adjoint
  contraction at fixed right amplitudes. The accepted source is reused
  during lower-rank subiterations. Explicit Lambda damping sets a minimum.
* CCSD and Lambda-CCSD retain a local extension of Eqs. (20)–(26).
  Each active doubles block monitors its signed contraction with the
  pair integrals. The dynamic fraction is capped at 0.8 and the larger
  of this fraction and the existing damping applies.

Partial energies use the working CC pair spaces. They are convergence
diagnostics and do not enter the reported correlation energy. The extra
contractions can increase wall time even if the iteration count falls.

Practical Advice
----------------

* DLPNO-CCSD/(T) is almost always faster than the corresponding canonical CCSD/(T) computation,
  and computations involving DLPNO-CCSD/(T) are encouraged to be performed on large molecules 
  as a more accurate alternative to DFT.

* For most computations, |dlpno__pno_convergence| ``TIGHT`` is recommended, especially 
  those involving non-covalent interactions. For larger systems where ``TIGHT`` is too expensive, 
  ``NORMAL`` for |dlpno__pno_convergence| while setting |dlpno__t_cut_pairs| to ``1.0e-5`` is recommended. 
  This has been shown to yield errors on the order of kJ/mol for non-covalent interactions [Jiang:2024:082502]_.

* Based on user allocated memory, disk/core storage for various integrals and tensors
  for DLPNO-CCSD/(T) are automatically determined. There is no need to toggle with the disk/core
  options for the average user.

* DLPNO-CCSDT, DLPNO-CCSDT(Q), and DLPNO-CCSDTQ substantially extend the molecular sizes
  accessible to post-CCSD(T) benchmarks relative to their canonical counterparts. They remain
  considerably more demanding than DLPNO-CCSD(T), and the linear-scaling regime may not be reached
  at system sizes practical on a typical laboratory workstation.

* Setting |dlpno__dlpno_toggle_memory| to ``false`` disables automatic changes to
  storage and DIIS settings. DLPNO-CCSDT and higher methods still check memory
  requirements. A stage stops if its estimated peak exceeds 90% of the
  allocated memory. These estimates are conservative and can exceed actual usage.

* DLPNO-CCSDT and higher methods require in-memory triples amplitudes. They ignore
  |dlpno__write_triples_amplitudes| and check the CCSDT memory and DIIS requirements
  before iterative (T). Both streamed (Q0) passes check the thread-local workspace
  and retained data before constructing the quadruples source.

* |dlpno__dlpno_ccsdt_disk_ints| and |dlpno__dlpno_ccsdtq_disk_ints| select disk
  storage for the largest TNO and QNO density-fitting integrals, respectively.
  TNO integrals default to disk only for DLPNO-CCSDTQ, which retains them through
  the quadruples iterations. QNO integrals default to memory. Automatic memory
  management can select disk storage for TNO integrals and DIIS history during
  the CCSDT memory check. Later checks can move QNO integrals to disk but cannot
  change TNO storage. CCSDTQ keeps DIIS history in memory when the
  estimated peak including history fits within 85% of the allocation.
  Otherwise, it uses bounded disk-backed chunks.

* For iterative :math:`(Q)`, |dlpno__write_quadruples_intermediates| stores the
  :math:`\Gamma_{ijkl}` source and reusable energy intermediates on disk. For
  standalone DLPNO-CCSDT(Q), this also stores the current :math:`T_4` amplitudes
  on disk. Automatic memory management can enable this option when the estimated
  peak exceeds 90% of the memory allocation.

* DLPNO-CCSDTQ keeps the single :math:`T_4` generation in memory during iterative
  :math:`(Q)`. |PSIfour| checks this requirement before allocating the amplitudes.
  A preliminary check uses the extended PAO domains before iterative
  :math:`(Q)`. The default |dlpno__t_cut_xpno| is three times
  |dlpno__t_cut_qno_full|. The diagonal ladder uses existing QNO buffers.
  For each canonical pair the off-diagonal ladder streams one
  projected source at a time, accumulating a tile of complete XPNO targets
  before projecting them back to QNOs. Target tiles share one eighth of the
  allocation, with at least one target per worker. Smaller tiles can require
  repeated source projections. The memory check budgets projection scratch
  separately. Both solvers release the pair-domain L and M corrections
  before this step. Automatic memory management can reduce the XPNO and triples
  worker counts independently and can exclude :math:`T_4` from DIIS.
  The calculation stops if the required in-core data and workspace exceed the budget.

* DLPNO-CCSDT, DLPNO-CCSDT(Q), and DLPNO-CCSDTQ require a |PSIfour| build with the optional
  Einsums 2.0 tensor library enabled (``ENABLE_Einsums=ON``). DLPNO-MP2, DLPNO-CCSD,
  and DLPNO-CCSD(T) remain available when Einsums support is disabled.

* For higher-order calculations, check convergence against a tighter
  |dlpno__pno_convergence| preset for representative systems.

* DLPNO-CCSDT(Q) is particularly useful in composite or focal-point schemes, where the
  higher-order correction is formed as the difference between DLPNO-CCSDT(Q) and a canonical
  DF-CCSD(T) or rank-corrected DLPNO-CCSD(T) energy. Such combinations can provide favorable
  cancellation of local-correlation truncation errors [Jiang:2025:144102]_.

  .. warning::

     Until `issue #3754 <https://github.com/psi4/psi4/issues/3754>`_ is resolved,
     avoid using the CBS driver to combine a CCSD(T)/CBS energy with a DLPNO
     post-CCSD(T) correction. When canonical and DLPNO methods share an energy
     label in the same basis, the driver can silently use zero for a required
     energy. Compute the CBS reference and the two terms of the correction
     separately, then add the energy difference to the reference.

* In DLPNO methods, it is recommended to freeze core orbitals (by setting |globals__freeze_core|
  to ``True``), since core excitations are known to be more sensitive to PNO truncations than
  valence truncations. If a non-frozen core computation is requested, all PNOs corresponding to core-core
  or core-virtual pairs have cutoffs scaled by ``T_CUT_PNO_CORE_SCALE`` (default ``1.0e-2``).

* DLPNO does not yet use molecular point-group symmetry. The SCF reference may be computed in its detected
  point group, after which the converged wavefunction is transformed to C1 for the DLPNO calculation. A
  user-supplied higher-symmetry SCF reference wavefunction is transformed in the same way.

* ROHF and high-spin UHF via QRO support full triples and quadruples,
  including the Brueckner variants. DLPNO-MP2 and the one-particle
  property driver require a closed-shell RHF reference.

Computation Size Limits
-----------------------

* Since DLPNO-CCSD(T) is linear-scaling, with access to sufficient computing resources, a DLPNO-CCSD(T) computation 
  can be possible with any system. In fact, for larger systems, Hartree-Fock becomes the bottleneck (not the coupled-cluster)!
  Below, we tabulate the roughly projected limits (number of atoms) of DLPNO-CCSD(T) across different access to hardware. All these limits 
  are with a standard polarized double zeta basis set. For larger basis sets, divide by 3 for an increase in cardinality, 
  2 for full set of diffuse functions, and 1.5 for partial diffuse functions (e.g. if the size limit is 100
  for cc-pVDZ, expect 30 for cc-pVTZ, 50 for aug-cc-pVDZ, and 70 for jun-cc-pVDZ). Estimates for larger amounts of RAM should be
  taken with a grain of salt, as the computation may be theoretically possible with DLPNO-CCSD, but may be hindered by the cost of
  the preceeding Hartree-Fock computation (in time or memory). New approaches to make Hartree-Fock more efficient in |PSIfour| are
  currently under investigation.

.. _`table:size_limits`:

.. table:: Expected size limits (number of atoms) of DLPNO-CCSD(T) computation

   +------------------+------------+-------------+-------------+
   | Hardware         | RAM        | Normal      | Tight       |
   +==================+============+=============+=============+
   | Home Desktop     | 32 GB      | 90-100      | 80-90       |
   +------------------+------------+-------------+-------------+
   | Lab Workstation  | 64 GB      | 120-150     | 100-120     |
   +------------------+------------+-------------+-------------+
   | Lab Workstation  | 192 GB     | 300-400     | 200-300     |
   +------------------+------------+-------------+-------------+
   | Lab Cluster      | 512 GB     | 700+        | 400+        |
   +------------------+------------+-------------+-------------+
   | Lab/HPC Cluster  | 1 TB       | 1000+       | 700+        |
   +------------------+------------+-------------+-------------+
   | HPC Cluster      | 3 TB       | 1500+       | 1000+       |
   +------------------+------------+-------------+-------------+

Key Differences with DLPNO-CCSD(T) in ORCA
------------------------------------------

While the DLPNO-CCSD(T) formulation in |PSIfour| is heavily inspired by the original method
proposed by Neese and coworkers in ORCA [Riplinger:2013:034106]_ [Riplinger:2013:134101]_ [Riplinger:2016:024109]_ 
[Guo:2018:011101]_, |PSIfour| employs different algorithms for certain parts of the procedure. 
Both represent linear-scaling CCSD(T) algorithms solved in the the local pair natural orbital basis, with convergence
to canonical CCSD(T) results as the local tolerances are tightened. However, the manner in which the PNO spaces are truncated as
well as how the CCSD equations are solved are different. Notable differences in implementation between the two algorithms are
highlighted below:

* The most notable difference is that the DLPNO-CCSD equations in |PSIfour| utilize T1-dressed Hamiltonian and Fock matrix elements,
  which significantly simplifies the number of working equations as well as the number of mathematical operations involved in solving
  the CCSD residual equations. Because of the reduced number of intermediates that are required, we find that the DLPNO-CCSD code in 
  |PSIfour| potentially uses less RAM than the ORCA formulation for a given |dlpno__pno_convergence|.
  The runtimes are expected to be similar.

* |PSIfour| often recovers slightly more CCSD correlation energy than ORCA due to additional PNO cutoffs |dlpno__t_cut_trace| 
  and |dlpno__t_cut_energy| used in addition to the normal |dlpno__t_cut_pno|. These result in larger and more robust PNO spaces at a given 
  |dlpno__pno_convergence| in |PSIfour|. The difference is typically small in terms of absolute energies (on the order of ``1.0e-3`` to ``1.0e-4`` Hartrees),
  with agreement on the order of 99.95% or better. Due to the different T1 formulation, it is not possible to exactly match ORCA and |PSIfour| 
  DLPNO-CCSD energies by adjusting keywords.

* |PSIfour| also couples MP2 weak pair amplitudes to CCSD strong pair amplitudes in solving the CCSD residual equations. In our
  formulation, this does not add significantly more time and memory since the most expensive algorithmic steps result from self-coupling 
  terms, such as the particle-particle ladder (:math:`R_{ij}^{ab} \mathrel{+}= B^{Q}_{ac} t_{ij}^{cd} B^{Q}_{bd}`). This is likely an
  additional source of the increased recovery of correlation energy in |PSIfour| compared to ORCA.

* The more robust PNO space combined with strong pair/weak pair couplings often give |PSIfour| a slight edge in terms of relative energies
  compared to canonical CCSD(T) at a given |dlpno__pno_convergence|, with comparable runtimes. This is showcased by the comparing conformation
  energies on large water clusters (16-17 waters), as shown in [Jiang:2024:082502]_.

* Another difference with ORCA is the use of Full LMP2 prescreening across all PNO convergence levels, as opposed to only TightPNO in ORCA.
  For a more direct comparison, one can set ``UseFullLMP2Guess true`` in the corresponding DLPNO-CCSD(T) input file in ORCA. For the triples 
  computation, ORCA defaults to the semicanonical (T0) approach given in [Riplinger:2013:134101]_ when specifying ``DLPNO-CCSD(T)`` in the
  input file, while our code defaults to the iterative (T) computation given in [Guo:2018:011101]_ with an ``energy('dlpno-ccsd(t)')`` call.
  To perform the iterative (T) computation in ORCA, one needs to specify ``DLPNO-CCSD(T1)``. In our code, the semicanonical (T0) 
  implementation of triples can be requested through ``energy('dlpno-ccsd(t0)')``.

* In benchmarking studies, users are encouraged to use both ORCA and |PSIfour|'s implementation. The main advantage of the code in ORCA
  is the capability to run across different nodes through MPI, while our code is designed for an optimal performance on a single node
  through OpenMP. Both codes should converge to similar answers for relative energies with larger basis sets and tighter cutoffs, especially 
  when extrapolated to the complete basis set (CBS) limit.
