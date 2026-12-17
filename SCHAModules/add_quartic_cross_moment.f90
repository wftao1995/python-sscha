subroutine add_quartic_cross_moment(uu, uf, block, n_pairs, n_samples)
  ! Add the Hermitian cross moment to the lower triangle of the response block.
  implicit none
  integer, intent(in) :: n_pairs, n_samples
  complex(kind=8), intent(in) :: uu(n_pairs, n_samples), uf(n_pairs, n_samples)
  complex(kind=8), intent(inout) :: block(n_pairs, n_pairs)
  !f2py threadsafe

  call zher2k('L', 'N', n_pairs, n_samples, (-0.25d0, 0.0d0), &
       uu, n_pairs, uf, n_pairs, 1.0d0, block, n_pairs)
end subroutine add_quartic_cross_moment
