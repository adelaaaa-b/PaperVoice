import pytest
from speaker_anon.metrics import wer,corpus_wer,eer,normalize,enroll

def test_weighted_wer():
    a=wer("A","B")
    b=wer("A B C D E F G H I","A B C D E F G H I")
    assert a["wer_counts"]=={"S":1,"D":0,"I":0,"N":1}
    assert corpus_wer([a,b])["wer"]==.1
    assert wer("A","A B C")["wer"]==2

def test_references_and_normalization():
    assert wer(None,"ABC")["wer"] is None
    assert wer("!!!","ABC")["wer_reason"]=="reference_empty_after_normalization"
    assert normalize("  Don't, ‘stop’!  ")=="DON'T STOP"
    assert wer("a b c","a")["wer_counts"]=={"S":0,"D":2,"I":0,"N":3}

def test_eer_full_roc():
    assert eer([.9,.8,.2,.1],[1,1,0,0])["eer"]==0
    assert eer([.4,.4,.4,.4],[1,1,0,0])["eer"]==.5
    assert eer([0,1],[1,0])["eer"]==1
    assert eer([1,1,0],[1,0,0])["eer"]==pytest.approx(1/3)
    assert eer([1],[1])["eer"] is None
    assert eer([],[])["eer"] is None

