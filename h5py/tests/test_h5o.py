import pytest

from .common import TestCase, make_name
from h5py import File, h5g, h5o


class SampleException(Exception):
    pass

def throwing(name, obj):
    raise SampleException(f"throwing exception for {name} {obj}")

class TestVisit(TestCase):
    def test_visit(self):
        fname = self.mktemp()
        fid = File(fname, 'w')
        fid.create_dataset(make_name(), (100,), dtype='uint8')
        with pytest.raises(SampleException, match='throwing exception'):
            fid.visititems(throwing)
        fid.close()

class TestComment(TestCase):
    def test_get_comment_long(self):
        """h5o.get_comment must return the comment itself, not the freed buffer"""
        text = b"a" * 5000
        with File(self.mktemp(), "w") as f:
            f.create_group("g")
            h5o.set_comment(f.id, text, obj_name=b"g")
            for _ in range(50):
                assert h5o.get_comment(f.id, b"", obj_name=b"g") == text
            assert h5g.open(f.id, b"/").get_comment(b"g") == text
