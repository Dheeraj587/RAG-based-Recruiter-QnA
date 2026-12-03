from rag_assesment.rrf import reciprocal_rank_fusion
def test_rrf_combines_rankings():
    ranked = reciprocal_rank_fusion([[1, 2, 3], [2, 1, 4]])
    assert ranked[0][0] in (1, 2)
    assert ranked[0][1] == ranked[1][1]
