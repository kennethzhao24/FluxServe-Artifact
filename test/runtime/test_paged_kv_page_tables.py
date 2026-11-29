"""``PagedKVCache.set_page_tables``: the page lists of a plan's rows go to the device in one write, and
only the rows whose list changed. The table must end up as if every row were written."""

import pytest
import torch

from fluxserve.backend.managers.kvcache import PagedKVCache


def _cache():
    return PagedKVCache(num_layers=1, batch_size=4, local_kv_heads=1, max_length=40, head_dim=2, page_size=8,
                        num_pages=24, dtype=torch.float32, device="cpu")


def _row(pages, width=5):
    return list(pages) + [0] * (width - len(pages))


def test_rows_are_written_and_a_shorter_list_clears_the_tail():
    cache = _cache()
    cache.set_page_tables([3, 1], [[7, 2, 11], [5, 13]])
    assert cache.page_table.tolist() == [_row([]), _row([5, 13]), _row([]), _row([7, 2, 11])]
    cache.set_page_tables(torch.tensor([3, 0]), [[7, 2], (9,)])
    assert cache.page_table.tolist() == [_row([9]), _row([5, 13]), _row([]), _row([7, 2])]
    cache.set_page_table(1, [5, 13, 4, 6, 8])
    assert cache.page_table[1].tolist() == [5, 13, 4, 6, 8]


def test_an_empty_list_leaves_the_row_and_the_last_of_two_lists_wins():
    cache = _cache()
    cache.set_page_tables([2], [[4, 5]])
    cache.set_page_tables([2, 0, 0], [[], [1], [3, 6]])
    assert cache.page_table.tolist() == [_row([3, 6]), _row([]), _row([4, 5]), _row([])]
    cache.set_page_tables([0, 0], [[8], [3, 6]])        # back to what the table holds: nothing to write
    assert cache.page_table[0].tolist() == _row([3, 6])


def test_unchanged_rows_are_not_written_again():
    cache = _cache()
    rows = [[7, 2, 11], [5, 13], [1], [9, 10]]
    cache.set_page_tables([0, 1, 2, 3], rows)
    table = cache.page_table.clone()
    writes = []

    class _Table:                                       # the table itself must not be touched below
        def __setitem__(self, index, values):
            writes.append((index.tolist(), values.tolist()))

    cache.page_table = _Table()
    cache.set_page_tables([0, 1, 2, 3], rows)           # a plan of paused rows: the same pages again
    assert writes == []
    cache.set_page_tables([0, 1, 2, 3], [rows[0], [5, 13, 14], rows[2], rows[3]])
    assert writes == [([1], [_row([5, 13, 14])])]       # one write, of the row that grew
    cache.page_table = table


@pytest.mark.parametrize("seq_ids,rows,message", [
    ([4], [[1]], "seq_id must be in"),
    ([0], [[1, 2, 3, 4, 5, 6]], "exceeds sequence capacity"),
    ([0], [[1, 0]], "must be positive"),
    ([0], [[1, 24]], "must be < num_pages"),
    ([0, 1], [[1]], "matching lengths"),
])
def test_invalid_rows_are_refused_and_nothing_is_written(seq_ids, rows, message):
    cache = _cache()
    cache.set_page_tables([0], [[2, 3]])
    with pytest.raises(ValueError, match=message):
        cache.set_page_tables([1] + seq_ids, [[9]] + rows)
    assert cache.page_table.tolist() == [_row([2, 3]), _row([]), _row([]), _row([])]
