// Copyright 2025-present the zvec project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "python_collection.h"
#include <algorithm>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <zvec/db/collection.h>
#include <zvec/db/doc_iterator.h>
#include "db/collection_query_internal.h"
#include "python_doc.h"

namespace zvec {

namespace {

// Batch-materialize a DocPtrList into a list of (id, score, fields, vectors)
// tuples in a single GIL-held section, avoiding per-doc _Doc wrappers and
// per-doc Python->C++ crossings on the hot query path. The forward/vector field
// lists are resolved once per batch rather than once per doc.
py::list docs_to_tuples(const DocPtrList &docs,
                        const CollectionSchema &schema) {
  const auto forward_fields = schema.forward_fields();
  const auto vector_fields = schema.vector_fields();
  py::list out(docs.size());
  for (size_t i = 0; i < docs.size(); ++i) {
    if (docs[i]) {
      out[i] = ZVecPyDoc::doc_to_tuple_with_fields(*docs[i], forward_fields,
                                                   vector_fields);
    } else {
      out[i] = py::none();
    }
  }
  return out;
}

}  // namespace

inline void throw_if_error(const Status &status) {
  switch (status.code()) {
    case StatusCode::OK:
      return;
    case StatusCode::NOT_FOUND:
      throw py::key_error(status.message());
    case StatusCode::INVALID_ARGUMENT:
      throw py::value_error(status.message());
    case StatusCode::CANCELLED:
      PyErr_SetString(PyExc_InterruptedError, status.c_str());
      throw py::error_already_set();
    case StatusCode::INTERNAL_ERROR:
    case StatusCode::ALREADY_EXISTS:
    case StatusCode::NOT_SUPPORTED:
    case StatusCode::PERMISSION_DENIED:
    case StatusCode::FAILED_PRECONDITION:
    case StatusCode::UNKNOWN:
    default:
      throw std::runtime_error(status.message());
  }
}


template <typename T>
T unwrap_expected(const tl::expected<T, Status> &exp) {
  if (exp.has_value()) {
    return exp.value();
  }
  throw_if_error(exp.error());
  return T{};
}

template <typename T>
T unwrap_expected(tl::expected<T, Status> &&exp) {
  if (exp.has_value()) {
    return std::move(exp).value();
  }
  throw_if_error(exp.error());
  return T{};
}

// Run a query with the GIL released, capturing docs + schema atomically under a
// single schema read lock (internal::query_result_snapshot), then materialize
// the batch into tuples after the GIL is reacquired and the read lock released.
template <typename Query>
py::list execute_for_python(const Collection &collection, const Query &query) {
  Result<internal::QueryResultSnapshot> result;
  {
    py::gil_scoped_release release;
    result = internal::query_result_snapshot(collection, query);
  }
  // GIL restored, schema read lock already released.
  auto snapshot = unwrap_expected(std::move(result));
  return docs_to_tuples(snapshot.docs, *snapshot.schema);
}

// Transfer ownership of the native buffer without a per-result Python loop.
template <typename T>
py::array_t<T> owned_array(std::vector<T> values) {
  auto buffer = std::make_unique<std::vector<T>>(std::move(values));
  const auto size = static_cast<py::ssize_t>(buffer->size());
  auto *ptr = buffer.get();
  py::capsule owner(ptr,
                    [](void *p) { delete static_cast<std::vector<T> *>(p); });
  buffer.release();
  return py::array_t<T>({size}, {static_cast<py::ssize_t>(sizeof(T))},
                        ptr->data(), owner);
}

static py::object query_vector_ids(
    const Collection &collection, const CollectionSchema &schema,
    const std::string &field_name,
    const py::array_t<float, py::array::c_style> &vectors, int topk,
    QueryParams::Ptr param, const std::string &filter, bool return_scores) {
  const auto *field = schema.get_vector_field(field_name);
  if (!field || field->data_type() != DataType::VECTOR_FP32)
    throw py::value_error("expected a dense FP32 field");
  const bool batch = vectors.ndim() == 2;
  if ((!batch && vectors.ndim() != 1) || vectors.size() == 0 ||
      vectors.shape(vectors.ndim() - 1) != field->dimension() ||
      reinterpret_cast<uintptr_t>(vectors.data()) % alignof(float))
    throw py::value_error("expected aligned vectors of shape (D,) or (N, D)");
  throw_if_error(validate_topk_and_output_fields(topk, std::nullopt));
  if (topk == 0) throw py::value_error("topk must be positive");
  const auto rows = batch ? vectors.shape(0) : 1;
  std::vector<py::ssize_t> shape{topk};
  if (batch) shape.insert(shape.begin(), rows);
  py::array_t<int64_t> ids(shape);
  std::optional<py::array_t<float>> scores;
  if (return_scores) scores.emplace(shape);
  auto *id = ids.mutable_data();
  auto *score = scores ? scores->mutable_data() : nullptr;
  const float *row = vectors.data();
  const size_t dim = field->dimension();
  SearchQuery query;
  query.topk_ = topk;
  query.filter_ = filter;
  query.target_.field_name_ = field_name;
  query.target_.query_params_ = std::move(param);
  {
    py::gil_scoped_release release;
    for (py::ssize_t i = 0; i < rows; ++i, row += dim) {
      query.target_.clause_ = VectorViewClause{
          {reinterpret_cast<const char *>(row), dim * sizeof(float)}, {}, {}};
      auto result =
          unwrap_expected(collection.query_internal_ids(query, return_scores));
      id = std::copy(result.ids.begin(), result.ids.end(), id);
      if (score)
        score = std::copy(result.scores.begin(), result.scores.end(), score);
    }
  }
  if (scores) return py::make_tuple(std::move(ids), std::move(*scores));
  return ids;
}

void ZVecPyCollection::Initialize(pybind11::module_ &m) {
  py::class_<GroupResult>(m, "_GroupResult")
      .def_readonly("group_by_value", &GroupResult::group_by_value_)
      .def_readonly("docs", &GroupResult::docs_);

  bind_iterator(m);

  py::class_<Collection, Collection::Ptr> collection(m, "_Collection");
  bind_db_methods(collection);
  bind_ddl_methods(collection);
  bind_dml_methods(collection);
  bind_dql_methods(collection);
  collection.def(py::pickle(
      [](const Collection &c) {
        return py::make_tuple(c.path(), c.schema(), c.options());
      },
      [](py::tuple t) {
        if (t.size() != 3) {
          throw std::runtime_error("Invalid tuple size for Collection pickle");
        }
        std::string path = t[0].cast<std::string>();
        auto schema = t[1].cast<CollectionSchema>();
        CollectionOptions options = t[2].cast<CollectionOptions>();
        auto result = Collection::Open(path, options);
        // auto result = Collection::CreateAndOpen(path, schema, options);
        return unwrap_expected(result);
      }));
}

void ZVecPyCollection::bind_db_methods(
    py::class_<Collection, Collection::Ptr> &col) {
  col.def_static("CreateAndOpen",
                 [](const std::string &path, const CollectionSchema &schema,
                    const CollectionOptions &options) {
                   Result<Collection::Ptr> result;
                   {
                     py::gil_scoped_release release;
                     result = Collection::CreateAndOpen(path, schema, options);
                   }
                   return unwrap_expected(result);
                 })
      .def_static("Open", [](const std::string &path,
                             const CollectionOptions &options) {
        Result<Collection::Ptr> result;
        {
          py::gil_scoped_release release;
          result = Collection::Open(path, options);
        }
        return unwrap_expected(result);
      });
}


void ZVecPyCollection::bind_ddl_methods(
    py::class_<Collection, Collection::Ptr> &col) {
  // bind collection properties
  col.def("Path",
          [](const Collection &self) {
            auto ret = self.path();
            return unwrap_expected(ret);
          })
      .def("Options",
           [](const Collection &self) {
             auto ret = self.options();
             return unwrap_expected(ret);
           })
      .def("Schema",
           [](const Collection &self) {
             auto ret = self.schema();
             return unwrap_expected(ret);
           })
      .def("Stats", [](const Collection &self) {
        auto ret = self.stats();
        return unwrap_expected(ret);
      });

  // bind collection ddl methods
  col.def("Close",
          [](Collection &self) {
            Status status;
            {
              py::gil_scoped_release release;
              status = self.close();
            }
            throw_if_error(status);
          })
      .def("Destroy",
           [](Collection &self) {
             Status status;
             {
               py::gil_scoped_release release;
               status = self.destroy();
             }
             throw_if_error(status);
           })
      .def("SyncWal",
           [](Collection &self) {
             Status status;
             {
               py::gil_scoped_release release;
               status = self.sync_wal();
             }
             throw_if_error(status);
           })
      .def("Flush", [](Collection &self) {
        Status status;
        {
          py::gil_scoped_release release;
          status = self.flush();
        }
        throw_if_error(status);
      });

  // binding index ddl methods
  col.def("CreateIndex",
          [](Collection &self, const std::string &column_name,
             const IndexParams::Ptr &index_options,
             const CreateIndexOptions &options) {
            Status status;
            {
              py::gil_scoped_release release;
              status = self.create_index(column_name, index_options, options);
            }
            throw_if_error(status);
          })
      .def("DropIndex",
           [](Collection &self, const std::string &column_name) {
             Status status;
             {
               py::gil_scoped_release release;
               status = self.drop_index(column_name);
             }
             throw_if_error(status);
           })
      .def("CancelOptimize", &Collection::cancel_optimize)
      .def("Optimize", [](Collection &self, const OptimizeOptions &options) {
        Status status;
        {
          py::gil_scoped_release release;
          status = self.optimize(options);
        }
        throw_if_error(status);
      });

  // binding column ddl methods
  col.def("AddColumn",
          [](Collection &self, const FieldSchema::Ptr &column_schema,
             const std::string &expression, const AddColumnOptions &options) {
            Status status;
            {
              py::gil_scoped_release release;
              status = self.add_column(column_schema, expression, options);
            }
            throw_if_error(status);
          })
      .def("DropColumn",
           [](Collection &self, std::string &column_name) {
             Status status;
             {
               py::gil_scoped_release release;
               status = self.drop_column(column_name);
             }
             throw_if_error(status);
           })
      .def("AlterColumn", [](Collection &self, std::string &column_name,
                             const std::string &rename,
                             const FieldSchema::Ptr &new_column_schema,
                             const AlterColumnOptions &options) {
        Status status;
        {
          py::gil_scoped_release release;
          status = self.alter_column(column_name, rename, new_column_schema,
                                     options);
        }
        throw_if_error(status);
      });
}

void ZVecPyCollection::bind_dml_methods(
    py::class_<Collection, Collection::Ptr> &col) {
  // bind collection upsert/insert/update/delete methods
  col.def("Insert",
          [](Collection &self, std::vector<Doc> &docs) {
            Result<WriteResults> result;
            {
              py::gil_scoped_release release;
              result = self.insert(docs);
            }
            return unwrap_expected(result);
          })
      .def("Update",
           [](Collection &self, std::vector<Doc> &docs) {
             Result<WriteResults> result;
             {
               py::gil_scoped_release release;
               result = self.update(docs);
             }
             return unwrap_expected(result);
           })
      .def("Upsert",
           [](Collection &self, std::vector<Doc> &docs) {
             Result<WriteResults> result;
             {
               py::gil_scoped_release release;
               result = self.upsert(docs);
             }
             return unwrap_expected(result);
           })
      .def("Delete",
           [](Collection &self, const std::vector<std::string> &pks) {
             Result<WriteResults> result;
             {
               py::gil_scoped_release release;
               result = self.delete_(pks);
             }
             return unwrap_expected(result);
           })
      .def("DeleteByFilter", [](Collection &self, const std::string &filter) {
        Status status;
        {
          py::gil_scoped_release release;
          status = self.delete_by_filter(filter);
        }
        throw_if_error(status);
      });
}

void ZVecPyCollection::bind_dql_methods(
    py::class_<Collection, Collection::Ptr> &col) {
  // Query with the GIL released, then materialize all hits into
  // (id, score, fields, vectors) tuples in one crossing (see docs_to_tuples).
  // execute_for_python captures the docs and the schema snapshot atomically
  // under one read lock, so concurrent DDL cannot desynchronize them, while
  // the binding signature stays unchanged from the legacy per-doc binding.
  col.def(
         "Query",
         [](const Collection &self, const SearchQuery &query) {
           return execute_for_python(self, query);
         },
         py::arg("query"),
         "Execute a query and return results as a list of "
         "(id, score, fields, vectors) tuples materialized in one batch.")
      // MultiQuery: multi query with reranker
      .def(
          "Query",
          [](const Collection &self, const MultiQuery &query) {
            return execute_for_python(self, query);
          },
          py::arg("query"),
          "Execute a multi query with re-ranking and return results as a "
          "list of (id, score, fields, vectors) tuples materialized in one "
          "batch.")
      .def(
          "QueryInternalIds",
          [](const Collection &self, const SearchQuery &query,
             bool return_scores) -> py::object {
            Result<InternalIdsQueryResult> result;
            {
              py::gil_scoped_release release;
              result = self.query_internal_ids(query, return_scores);
            }
            auto output = unwrap_expected(std::move(result));
            auto ids = owned_array(std::move(output.ids));
            if (!return_scores) return ids;
            return py::make_tuple(std::move(ids),
                                  owned_array(std::move(output.scores)));
          },
          py::arg("query"), py::arg("return_scores") = false,
          R"doc(Execute a single query and return internal numeric IDs.

Accepts the same single-target SearchQuery object as Query. Returns an owning
int64 array, or (IDs, float32 scores) with return_scores=True. Scores include
refinement. Eligible dense queries use the specialized low-latency path;
other query shapes use regular Query semantics. Use ResolveInternalIds to
convert IDs to user primary keys.
)doc")
      .def("QueryInternalIds", &query_vector_ids, py::arg("schema"),
           py::arg("field_name"), py::arg("vectors").noconvert(),
           py::arg("topk"), py::arg("param"), py::arg("filter"),
           py::arg("return_scores"))
      .def(
          "ResolveInternalIds",
          [](const Collection &self, const std::vector<int64_t> &ids) {
            Result<std::vector<std::optional<std::string>>> result;
            {
              py::gil_scoped_release release;
              result = self.resolve_internal_ids(ids);
            }
            return unwrap_expected(std::move(result));
          },
          py::arg("ids"),
          R"doc(Convert internal numeric IDs to user primary keys.

Positions are preserved. Padding ID -1 and IDs that are deleted or unknown
are returned as None.
)doc")
      .def("GroupByQuery",
           [](const Collection &self, const GroupByVectorQuery &query) {
             Result<GroupResults> result;
             {
               py::gil_scoped_release release;
               result = self.group_by_query(query);
             }
             return unwrap_expected(result);
           })
      .def(
          "Fetch",
          [](const Collection &self, const std::vector<std::string> &pks,
             const std::optional<std::vector<std::string>> &output_fields,
             bool include_vector) {
            Result<DocPtrMap> result;
            {
              py::gil_scoped_release release;
              result = self.fetch(pks, output_fields, include_vector);
            }
            // return DocPtrMap
            return unwrap_expected(result);
          },
          py::arg("pks"), py::arg("output_fields") = py::none(),
          py::arg("include_vector") = true)
      .def(
          "CreateIterator",
          [](Collection &self,
             const std::optional<std::vector<std::string>> &output_fields,
             bool include_vector) {
            IteratorOptions options;
            options.output_fields_ = output_fields;
            options.include_vector_ = include_vector;
            Result<DocIterator::Ptr> result;
            {
              py::gil_scoped_release release;
              result = self.create_iterator(options);
            }
            return unwrap_expected(result);
          },
          py::arg("output_fields") = py::none(),
          py::arg("include_vector") = true,
          // The collection must outlive the returned iterator (documented
          // contract); keep it
          // alive automatically in the binding too.
          py::keep_alive<0, 1>(),
          "Create a document iterator to traverse all documents.")
      .def(
          "_debug_hnsw_storage_mode",
          [](const Collection &self, const std::string &column_name) {
            const auto result = self.debug_get_hnsw_storage_mode(column_name);
            return unwrap_expected(result);
          },
          py::arg("column_name"),
          "Debug-only: returns the storage mode of the HNSW entity on the "
          "given vector column. One of 'mmap', 'buffer_pool', 'contiguous'. "
          "Raises KeyError if no HNSW index exists on the column, or "
          "ValueError if the column's index is not an HNSW index. Intended "
          "for introspection and testing only; not part of the stable API.");
}

void ZVecPyCollection::bind_iterator(py::module_ &m) {
  // Document iterator: Python iterator protocol (__iter__ / __next__).
  // Constructed only via Collection.create_iterator (no py::init).
  py::class_<DocIterator, DocIterator::Ptr>(m, "_DocIterator")
      .def("__iter__", [](py::object self) { return self; })
      .def("__next__",
           [](DocIterator &self) {
             Result<Doc::Ptr> result;
             {
               py::gil_scoped_release release;
               result = self.next();
             }
             // !has_value() -> error (raises); value()==nullptr -> EOF
             auto doc = unwrap_expected(result);
             if (doc == nullptr) {
               throw py::stop_iteration();
             }
             return doc;
           })
      .def("close", [](DocIterator &self) {
        py::gil_scoped_release release;
        self.close();
      });
}

}  // namespace zvec
