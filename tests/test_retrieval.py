import tempfile,unittest
from pathlib import Path
import numpy as np
from retrieval import load_chunks,HybridRetriever

class TestRetrieval(unittest.TestCase):
 def test_ingestion_preserves_offsets_and_excludes_page_fragments(self):
  with tempfile.TemporaryDirectory() as d:
   text='12\n\n'+('Relevant evidence about a particular subject. '*12)
   Path(d,'source.txt').write_text(text)
   docs=load_chunks(d)
   self.assertTrue(docs)
   for doc in docs:
    self.assertEqual(text[doc.metadata['start_index']:doc.metadata['end_index']],doc.page_content)
    self.assertGreater(len(doc.page_content),100)
 def test_empty_corpus_fails_clearly(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):load_chunks(d)
 def test_hybrid_ranks_matching_document_and_handles_empty_query(self):
  from langchain_core.documents import Document
  class Embeddings:
   def embed_documents(self,texts):return [[1.,0.],[0.,1.]]
   def embed_query(self,text):
    if not text:raise AssertionError('Empty queries must not reach the embedding model')
    return [0.,1.]
  docs=[Document(page_content='apples orchards fruit harvest'),Document(page_content='breathing relaxation exercise calm')]
  retriever=HybridRetriever(docs,Embeddings(),k=1)
  self.assertEqual(retriever.invoke('breathing exercise')[0],docs[1])
  self.assertEqual(retriever.invoke(''),[])
  self.assertEqual(retriever.invoke('according to the booklet'),[])

 def test_normalization_preserves_read_only_provider_embeddings(self):
  from langchain_core.documents import Document
  from unittest.mock import Mock

  documents = [Document(page_content='apple orchard'), Document(page_content='forest hiking')]
  document_vectors = np.array([[3., 0.], [0., 2.]], dtype=np.float32)
  query_vector = np.array([0., 5.], dtype=np.float32)
  document_vectors.setflags(write=False)
  query_vector.setflags(write=False)
  embeddings = Mock()
  embeddings.embed_documents.return_value = document_vectors
  embeddings.embed_query.return_value = query_vector

  retriever = HybridRetriever(documents, embeddings, k=1)
  self.assertEqual(retriever.invoke('forest'), [documents[1]])
  np.testing.assert_array_equal(document_vectors, [[3., 0.], [0., 2.]])
  np.testing.assert_array_equal(query_vector, [0., 5.])

 def test_ingestion_preserves_offsets_in_windows_line_endings(self):
  text = ("Repeated source line with enough words for retrieval.\r\n" * 40)
  with tempfile.TemporaryDirectory() as directory:
   Path(directory, "source.txt").write_bytes(text.encode("utf-8"))
   chunks = load_chunks(directory)
   self.assertGreater(len(chunks), 1)
   for chunk in chunks:
    start = chunk.metadata["start_index"]
    end = chunk.metadata["end_index"]
    self.assertGreaterEqual(start, 0)
    self.assertIn("\r\n", chunk.page_content)
    self.assertEqual(text[start:end], chunk.page_content)

 def test_invalid_embedding_shapes_and_nonfinite_values_are_rejected(self):
  from langchain_core.documents import Document
  from unittest.mock import Mock

  documents = [Document(page_content="orchard harvest"), Document(page_content="forest hiking")]
  embeddings = Mock()
  for vectors in ([[1., 0.]], [[1., 0.]] * 3, [[], []], [[1., 0.], [0., np.nan]]):
   with self.subTest(document_vectors=vectors):
    embeddings.embed_documents.return_value = vectors
    with self.assertRaisesRegex(ValueError, "Document embeddings"):
     HybridRetriever(documents, embeddings)

  embeddings.embed_documents.return_value = [[1., 0.], [0., 1.]]
  retriever = HybridRetriever(documents, embeddings)
  for vector in ([1.], [[1., 0.]], [1., np.inf]):
   with self.subTest(query_vector=vector):
    embeddings.embed_query.return_value = vector
    with self.assertRaisesRegex(ValueError, "Query embedding"):
     retriever.invoke("forest")
