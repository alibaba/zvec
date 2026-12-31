"""Public HNSW/IVF PQ configuration, persistence and coarse/refine behavior."""

import pickle
import re

import numpy as np
import pytest
import zvec


def index_param(kind, **kwargs):
    if kind == "ivf":
        return zvec.IVFIndexParam(n_list=4, n_iters=3, **kwargs)
    return zvec.HnswIndexParam(m=16, ef_construction=100, **kwargs)


def query_param(kind, **kwargs):
    if kind == "ivf":
        return zvec.IVFQueryParam(nprobe=4, **kwargs)
    return zvec.HnswQueryParam(ef=2000, **kwargs)


@pytest.mark.parametrize(
    "kind,bits,fast_scan",
    [
        ("ivf", 8, False),
        ("ivf", 4, False),
        ("ivf", 4, True),
        ("hnsw", 8, False),
        ("hnsw", 4, False),
    ],
)
@pytest.mark.parametrize("rotate", [False, True])
def test_pq_parameter_round_trip(kind, bits, fast_scan, rotate):
    qp = zvec.QuantizerParam(
        enable_rotate=rotate,
        num_chunk=4,
        num_bits=bits,
        fast_scan=fast_scan,
        opq_iter=3,
        opq_pq_iter=2,
    )
    param = index_param(
        kind,
        metric_type=zvec.MetricType.L2,
        quantize_type=zvec.QuantizeType.PQ,
        quantizer_param=qp,
    )
    assert pickle.loads(pickle.dumps(qp)) == qp
    restored = pickle.loads(pickle.dumps(param))
    assert restored.quantizer_param == qp
    assert restored.to_dict() == param.to_dict()
    assert param.to_dict()["quantizer_param"] == qp.to_dict()
    assert '"fast_scan"' in repr(param)


def test_legacy_quantizer_and_ivf_pickle():
    qp = zvec.QuantizerParam.__new__(zvec.QuantizerParam)
    qp.__setstate__((True,))
    assert qp.enable_rotate
    assert qp.num_chunk == 8 and qp.num_bits == 8
    assert not qp.fast_scan
    assert not qp.use_residual
    qp = zvec.QuantizerParam.__new__(zvec.QuantizerParam)
    qp.__setstate__((False, 4, 4, False, 5, 4))
    assert not qp.use_residual
    for state in [
        (zvec.MetricType.L2, 4, 3, False, zvec.QuantizeType.INT8),
        (zvec.MetricType.L2, 4, 3, False, zvec.QuantizeType.INT8, True),
    ]:
        param = zvec.IVFIndexParam.__new__(zvec.IVFIndexParam)
        param.__setstate__(state)
        assert param.quantizer_param.enable_rotate == (len(state) == 6)
        assert param.quantizer_param.num_bits == 8


@pytest.mark.parametrize(
    "kind,bits,fast_scan",
    [
        ("ivf", 8, False),
        ("ivf", 4, False),
        ("ivf", 4, True),
        ("hnsw", 8, False),
        ("hnsw", 4, False),
    ],
)
@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize(
    "metric", [zvec.MetricType.L2, zvec.MetricType.IP, zvec.MetricType.COSINE]
)
def test_pq_collection_reopen_and_refine(
    tmp_path, kind, bits, fast_scan, rotate, metric
):
    rng = np.random.default_rng(903)
    vectors = rng.normal(size=(1100, 16)).astype(np.float32)
    query = rng.normal(size=16).astype(np.float32)
    qp = zvec.QuantizerParam(
        enable_rotate=rotate,
        num_chunk=4,
        num_bits=bits,
        fast_scan=fast_scan,
        opq_iter=2,
        opq_pq_iter=2,
    )
    schema = zvec.CollectionSchema(
        name="ivf_pq",
        vectors=[
            zvec.VectorSchema(
                "vector",
                zvec.DataType.VECTOR_FP32,
                dimension=16,
                index_param=index_param(
                    kind,
                    metric_type=metric,
                    quantize_type=zvec.QuantizeType.PQ,
                    quantizer_param=qp,
                ),
            )
        ],
    )
    path = str(tmp_path / "index")
    coll = zvec.create_and_open(path, schema)
    try:
        for start in range(0, len(vectors), 200):
            statuses = coll.insert(
                [
                    zvec.Doc(id=str(i), vectors={"vector": vectors[i].tolist()})
                    for i in range(start, min(start + 200, len(vectors)))
                ]
            )
            assert all(status.ok() for status in statuses)
        # Untrained writer blocks remain searchable through raw Flat.
        assert coll.query(
            zvec.Query(field_name="vector", vector=query.tolist()), topk=5
        )
        coll.optimize()
        before = coll.query(
            zvec.Query(
                field_name="vector",
                vector=query.tolist(),
                param=query_param(kind),
            ),
            topk=40,
            output_fields=[],
        )
    finally:
        coll.close()
    coll = zvec.open(path, zvec.CollectionOption(read_only=True, enable_mmap=True))
    try:
        restored = coll.schema.vector("vector").index_param
        assert restored.quantize_type == zvec.QuantizeType.PQ
        assert restored.quantizer_param == qp
        coarse = coll.query(
            zvec.Query(
                field_name="vector",
                vector=query.tolist(),
                param=query_param(kind),
            ),
            topk=40,
            output_fields=[],
        )
        assert [doc.id for doc in coarse] == [doc.id for doc in before]
        np.testing.assert_allclose(
            [doc.score for doc in coarse], [doc.score for doc in before]
        )
        refined = coll.query(
            zvec.Query(
                field_name="vector",
                vector=query.tolist(),
                param=query_param(kind, is_using_refiner=True, scale_factor=4),
            ),
            topk=10,
            output_fields=[],
        )
        ids = np.array([int(doc.id) for doc in coarse])
        candidates = vectors[ids]
        if metric == zvec.MetricType.L2:
            scores = np.sum((candidates - query) ** 2, axis=1)
            order = np.argsort(scores)[:10]
        else:
            scores = candidates @ query
            if metric == zvec.MetricType.COSINE:
                scores /= np.linalg.norm(candidates, axis=1) * np.linalg.norm(query)
            order = np.argsort(-scores)[:10]
            if metric == zvec.MetricType.COSINE:
                scores = 1.0 - scores
        # Verify optimize built compressed postings rather than leaving the raw Flat fallback.
        assert np.max(np.abs(np.array([doc.score for doc in coarse]) - scores)) > 1e-4
        assert [int(doc.id) for doc in refined] == ids[order].tolist()
        np.testing.assert_allclose(
            [doc.score for doc in refined], scores[order], rtol=1e-4, atol=1e-5
        )
    finally:
        coll.close()


@pytest.mark.parametrize(
    "metric", [zvec.MetricType.L2, zvec.MetricType.IP, zvec.MetricType.COSINE]
)
def test_ivf_pq_id_score_projection(tmp_path, metric):
    """The ID/score shortcut matches a materialized query, including ties."""
    data = np.random.default_rng(22).normal(size=(550, 16)).astype(np.float32)
    data = np.repeat(data, 2, axis=0)
    index = index_param(
        "ivf",
        metric_type=metric,
        quantize_type=zvec.QuantizeType.PQ,
        quantizer_param=zvec.QuantizerParam(num_chunk=4, num_bits=4, fast_scan=True),
    )
    schema = zvec.CollectionSchema(
        "fastscan",
        fields=[zvec.FieldSchema("num", zvec.DataType.INT64)],
        vectors=[
            zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 16, index_param=index)
        ],
    )
    path = str(tmp_path / "index")
    coll = zvec.create_and_open(path, schema)
    try:
        docs = [
            zvec.Doc(id=f"商品-{i}", vectors={"v": v.tolist()}, fields={"num": i})
            for i, v in enumerate(data)
        ]
        for start in range(0, len(docs), 512):
            assert all(status.ok() for status in coll.insert(docs[start : start + 512]))
        coll.optimize()
    finally:
        coll.close()

    for read_only in (True, False):
        coll = zvec.open(path, zvec.CollectionOption(read_only=read_only))
        try:

            def compare(vector, refine, **kwargs):
                param = query_param("ivf", is_using_refiner=refine, scale_factor=4)
                query = zvec.Query("v", vector=vector, param=param)
                expected = coll.query(query, topk=9, output_fields=["num"], **kwargs)
                hits = coll.query(query, topk=9, output_fields=[], **kwargs)
                assert len(hits) == 9
                assert [(d.id, d.score) for d in hits] == [
                    (d.id, d.score) for d in expected
                ]
                assert all(
                    isinstance(d, zvec.Doc) and not d.fields and not d.vectors
                    for d in hits
                )
                hits[0].fields["num"] = -1
                assert not hits[1].fields
                return hits

            for refine in (False, True):
                for vector in (data[0], data[0].tolist(), data[0].astype(np.float64)):
                    compare(vector, refine)
                # A dense view with negative strides must gather its values.
                view = data[0, ::-1]
                assert [d.id for d in compare(view, refine)] == [
                    d.id for d in compare(view.copy(), refine)
                ]
            compare(data[0], True, filter="num >= 20")
            if read_only:
                # Both projections must respect NumPy's overflow policy.
                for value in (1e40, -1e40):
                    vector = data[0].tolist()
                    vector[0] = value
                    query = zvec.Query("v", vector=vector, param=query_param("ivf"))
                    with np.errstate(over="raise"):
                        for fields in (["num"], []):
                            with pytest.raises(FloatingPointError):
                                coll.query(query, topk=9, output_fields=fields)

                # A failed direct search should surface the original error
                # without retrying and wrapping it in a SQL execution error.
                invalid = query_param("ivf", is_using_refiner=True, scale_factor=-1)
                query = zvec.Query("v", vector=data[0], param=invalid)
                with pytest.raises(RuntimeError, match="^Failed to search vector"):
                    coll.query(query, topk=9, output_fields=[])
            else:
                first = compare(data[0], True)[0].id
                assert coll.delete(first).ok()
                assert all(d.id != first for d in compare(data[0], True))
        finally:
            coll.close()


def test_legacy_hnsw_pickle():
    for state in [
        (zvec.MetricType.L2, 16, 100, zvec.QuantizeType.INT8, False),
        (
            zvec.MetricType.L2,
            16,
            100,
            zvec.QuantizeType.INT8,
            False,
            True,
            True,
            zvec.DataType.VECTOR_FP16,
        ),
    ]:
        param = zvec.HnswIndexParam.__new__(zvec.HnswIndexParam)
        param.__setstate__(state)
        assert param.quantizer_param.enable_rotate == (len(state) == 8)
        assert param.quantizer_param.num_bits == 8


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("enable_mmap", [False, True])
def test_hnsw_pq_incremental_writes_and_retraining(tmp_path, bits, enable_mmap):
    zvec.init()
    rng = np.random.default_rng(137)
    vectors = rng.normal(size=(303, 16)).astype(np.float32)
    qp = zvec.QuantizerParam(num_chunk=4, num_bits=bits)
    param = zvec.HnswIndexParam(
        metric_type=zvec.MetricType.L2,
        m=16,
        ef_construction=100,
        quantize_type=zvec.QuantizeType.PQ,
        quantizer_param=qp,
        flat_data_type=zvec.DataType.VECTOR_FP16,
    )
    schema = zvec.CollectionSchema(
        name="pq_writes",
        vectors=[
            zvec.VectorSchema(
                "vector", zvec.DataType.VECTOR_FP32, 16, index_param=param
            )
        ],
    )
    path = str(tmp_path / "index")
    option = zvec.CollectionOption(enable_mmap=enable_mmap)
    coll = zvec.create_and_open(path, schema, option=option)

    def check(ids):
        hits = coll.query(
            zvec.Query(
                "vector",
                vector=vectors[302].tolist(),
                param=zvec.HnswQueryParam(is_linear=True, is_using_refiner=True),
            ),
            topk=400,
        )
        assert {hit.id for hit in hits} == ids
        assert coll.schema.vector("vector").index_param.quantizer_param == qp

    try:
        for start in range(0, 300, 100):
            statuses = coll.insert(
                [
                    zvec.Doc(id=str(i), vectors={"vector": vectors[i].tolist()})
                    for i in range(start, start + 100)
                ]
            )
            assert all(status.ok() for status in statuses)
        coll.optimize()
        coll.close()
        coll = zvec.open(path, option)
        assert coll.insert(
            zvec.Doc(id="300", vectors={"vector": vectors[300].tolist()})
        ).ok()
        assert coll.update(
            zvec.Doc(id="1", vectors={"vector": vectors[301].tolist()})
        ).ok()
        assert coll.delete("0").ok()
        expected = {str(i) for i in range(1, 301)}
        check(expected)
        coll.optimize()
        check(expected)
        coll.close()
        coll = zvec.open(path, option)
        check(expected)
    finally:
        coll.close()


@pytest.mark.parametrize(
    "kwargs,error",
    [
        (
            {"fast_scan": True, "num_bits": 4},
            "fast_scan requires IVF index_type; got HNSW",
        ),
        ({"num_chunk": 0}, "num_chunk must be greater than 0; got 0"),
        (
            {"num_chunk": 17},
            "PQ num_chunk must not exceed dimension; got num_chunk=17, dimension=16",
        ),
        (
            {"use_residual": True},
            "use_residual requires num_bits=4 and fast_scan=False",
        ),
        (
            {"num_bits": 4, "use_residual": True, "fast_scan": True},
            "use_residual requires num_bits=4 and fast_scan=False",
        ),
        ({"num_bits": 4, "use_residual": True}, "use_residual requires IVF-PQ with L2"),
        ({"num_bits": 6}, "num_bits must be 4 or 8; got 6"),
        (
            {"num_chunk": 3, "num_bits": 4},
            "PQ4 requires dimension divisible by num_chunk; got dimension=16, num_chunk=3",
        ),
        (
            {"enable_rotate": True, "opq_iter": 0},
            "opq_iter must be greater than 0; got 0",
        ),
        (
            {"enable_rotate": False, "opq_iter": 0},
            "opq_iter must be greater than 0; got 0",
        ),
        (
            {"enable_rotate": False, "opq_pq_iter": 0},
            "opq_pq_iter must be greater than 0; got 0",
        ),
    ],
)
def test_hnsw_pq_rejects_invalid_configuration(tmp_path, kwargs, error):
    schema = zvec.CollectionSchema(
        name="invalid_pq",
        vectors=[
            zvec.VectorSchema(
                "vector",
                zvec.DataType.VECTOR_FP32,
                16,
                index_param=zvec.HnswIndexParam(
                    quantize_type=zvec.QuantizeType.PQ,
                    quantizer_param=zvec.QuantizerParam(**kwargs),
                ),
            )
        ],
    )
    with pytest.raises(ValueError, match=re.escape(error)):
        coll = zvec.create_and_open(str(tmp_path / "index"), schema)
        coll.close()


def test_quantizer_validates_unused_configuration(tmp_path):
    qp = zvec.QuantizerParam(num_chunk=0)
    assert not qp.enable_rotate
    # Construction and pickle remain available; validation happens on schema use.
    qp = pickle.loads(pickle.dumps(qp))
    schema = zvec.CollectionSchema(
        name="invalid_unused_quantizer",
        vectors=[
            zvec.VectorSchema(
                "vector",
                zvec.DataType.VECTOR_FP32,
                16,
                index_param=zvec.HnswIndexParam(
                    quantize_type=zvec.QuantizeType.UNDEFINED,
                    quantizer_param=qp,
                ),
            )
        ],
    )
    with pytest.raises(ValueError, match="num_chunk must be greater than 0; got 0"):
        coll = zvec.create_and_open(str(tmp_path / "index"), schema)
        coll.close()


def test_default_quantizer_configuration_is_valid(tmp_path):
    param = zvec.HnswIndexParam(quantize_type=zvec.QuantizeType.PQ)
    schema = zvec.CollectionSchema(
        name="default_quantizer",
        vectors=[
            zvec.VectorSchema(
                "vector", zvec.DataType.VECTOR_FP32, 16, index_param=param
            )
        ],
    )
    coll = zvec.create_and_open(str(tmp_path / "index"), schema)
    coll.close()


@pytest.mark.parametrize("residual", [False, True])
def test_ivf_pq4_recall_across_shifted_clusters(tmp_path, residual):
    # Each list has the same local geometry. Encoding the large offsets in
    # every chunk leaves too few of PQ4's 16 entries for the local variation.
    rng = np.random.default_rng(42)
    local = rng.normal(size=(512, 16)).astype(np.float32)
    data = np.vstack([local + offset for offset in (-150, -50, 50, 150)])
    rng.shuffle(data)
    options = {"use_residual": True} if residual else {}
    qp = zvec.QuantizerParam(num_chunk=4, num_bits=4, **options)
    assert pickle.loads(pickle.dumps(qp)) == qp
    param = index_param(
        "ivf",
        metric_type=zvec.MetricType.L2,
        quantize_type=zvec.QuantizeType.PQ,
        quantizer_param=qp,
    )
    schema = zvec.CollectionSchema(
        "shifted",
        vectors=[
            zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 16, index_param=param)
        ],
    )
    path = str(tmp_path / "pq4")
    coll = zvec.create_and_open(path, schema)
    try:
        for start in range(0, len(data), 512):
            docs = [
                zvec.Doc(id=str(i), vectors={"v": row.tolist()})
                for i, row in enumerate(data[start : start + 512], start)
            ]
            assert all(status.ok() for status in coll.insert(docs))
        coll.optimize()
    finally:
        coll.close()

    coll = zvec.open(path)
    try:
        restored = coll.schema.vector("v").index_param
        assert type(restored) is zvec.IVFIndexParam
        assert restored.quantizer_param == qp
        assert restored.to_dict()["quantizer_param"] == qp.to_dict()
        assert pickle.loads(pickle.dumps(restored)).quantizer_param == qp
        # Probe every list, with no exact reranking to mask PQ errors.
        query = query_param("ivf", is_using_refiner=False)
        hits = 0
        for i in range(256):
            q = zvec.Query("v", vector=data[i].tolist(), param=query)
            hits += coll.query(q, topk=1, output_fields=[])[0].id == str(i)
        if residual:
            assert hits >= 230
        else:
            assert hits > 0
    finally:
        coll.close()


@pytest.mark.parametrize("enable_mmap", [True, False])
def test_residual_opq_filtered_scores_match_full_scan(tmp_path, enable_mmap):
    # The indexed predicate selects interleaved keys from many IVF lists.
    # Compare the candidate-ID path with an independent scan of all lists.
    data = np.random.default_rng(73).normal(size=(2048, 16)).astype(np.float32)
    param = zvec.IVFIndexParam(
        metric_type=zvec.MetricType.L2,
        n_list=27,
        n_iters=3,
        quantize_type=zvec.QuantizeType.PQ,
        quantizer_param=zvec.QuantizerParam(
            num_chunk=4,
            num_bits=4,
            enable_rotate=True,
            use_residual=True,
            opq_iter=2,
            opq_pq_iter=2,
        ),
    )
    schema = zvec.CollectionSchema(
        "filtered_pq4",
        fields=[
            zvec.FieldSchema(
                "group_id", zvec.DataType.INT32, index_param=zvec.InvertIndexParam()
            )
        ],
        vectors=[
            zvec.VectorSchema("v", zvec.DataType.VECTOR_FP32, 16, index_param=param)
        ],
    )
    path = str(tmp_path / "index")
    coll = zvec.create_and_open(path, schema)
    try:
        for start in range(0, len(data), 512):
            docs = [
                zvec.Doc(
                    id=str(i),
                    fields={"group_id": i % 16},
                    vectors={"v": data[i].tolist()},
                )
                for i in range(start, start + 512)
            ]
            assert all(status.ok() for status in coll.insert(docs))
        coll.optimize()
    finally:
        coll.close()

    coll = zvec.open(
        path, zvec.CollectionOption(read_only=True, enable_mmap=enable_mmap)
    )
    try:
        for i in (17, 103):
            query = zvec.Query(
                "v",
                vector=data[i].tolist(),
                param=zvec.IVFQueryParam(nprobe=27, is_using_refiner=False),
            )
            full = coll.query(query, topk=len(data), output_fields=[])
            expected = {d.id: d.score for d in full if int(d.id) % 16 == 3}
            assert len(expected) == 128
            hits = coll.query(query, filter="group_id = 3", topk=128, output_fields=[])
            assert {d.id: d.score for d in hits} == expected
    finally:
        coll.close()
