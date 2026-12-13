import numpy as np

from ppe_edge.core import letterbox, nms, postprocess, split_ids, voc_to_yolo

VOC = """<annotation><size><width>200</width><height>100</height></size>
<object><name>helmet</name><bndbox><xmin>10</xmin><ymin>10</ymin><xmax>50</xmax><ymax>30</ymax></bndbox></object>
<object><name>Head</name><bndbox><xmin>100</xmin><ymin>0</ymin><xmax>300</xmax><ymax>50</ymax></bndbox></object>
<object><name>dog</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>9</xmax><ymax>9</ymax></bndbox></object>
</annotation>"""

def test_voc_to_yolo_converts_clips_and_skips_unknown():
    lines = voc_to_yolo(VOC)
    assert lines[0] == "0 0.150000 0.200000 0.200000 0.200000"
    assert lines[1].startswith("1 0.750000 0.250000 0.500000")  # clipped to width 200
    assert len(lines) == 2

def test_split_is_deterministic_and_disjoint():
    ids = [f"i{k}" for k in range(100)]
    a, b = split_ids(ids), split_ids(list(reversed(ids)))
    assert a == b
    assert sum(len(v) for v in a.values()) == 100 and len(a["test"]) == 15
    assert not set(a["test"]) & set(a["train"])

def test_letterbox_shape_and_padding():
    x, r, (px, py) = letterbox(np.zeros((320, 640, 3), np.uint8))
    assert x.shape == (1, 3, 640, 640) and r == 1.0 and (px, py) == (0, 160)
    assert abs(x[0, 0, 0, 0] - 114 / 255) < 1e-6

def test_nms_suppresses_overlap():
    b = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [20, 20, 30, 30]], float)
    assert nms(b, np.array([0.9, 0.8, 0.7])) == [0, 2]

def test_postprocess_maps_back_to_image():
    out = np.zeros((1, 7, 3), np.float32)
    out[0, :, 0] = [320, 320, 100, 50, 0.9, 0.1, 0.0]   # helmet
    out[0, :, 1] = [322, 321, 100, 50, 0.8, 0.0, 0.0]   # duplicate -> suppressed
    out[0, :, 2] = [100, 400, 20, 20, 0.0, 0.1, 0.0]    # below conf
    d = postprocess(out, r=0.5, pad=(0, 160))
    assert len(d) == 1 and d[0][5] == 0
    assert np.allclose(d[0][:4], [540, 270, 740, 370])
