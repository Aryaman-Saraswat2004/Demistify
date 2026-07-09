export interface Chunk {
  id: string;
  content: string;
  doc_type: string;
  source: string;
  file_name: string;
}

export interface Concept {
  concept_id: string;
  label: string[];
  doc_type_distribution: {
    text: number;
    code: number;
  };
  chunks: Chunk[];
  num_chunks: number;
}

export interface QueryResponse {
  intent: string;
  concepts: Concept[];
  num_chunks: number;
  num_concepts: number;
}

export interface GraphNode {
  concept_id: string;
  type: string;
  chunk_index?: number;
  chunk_meta?: Chunk;
  x: number;
  y: number;
}

export interface GraphEdge {
  source: string;
  target: string;
  weight: number;
}

export interface GraphData {
  intent: string;
  num_concepts: number;
  concepts: Array<{
    concept_id: string;
    label: string[];
    doc_type_distribution: {
      text: number;
      code: number;
    };
    num_chunks: number;
  }>;
  layout: {
    chunks: GraphNode[];
    centroids: GraphNode[];
  };
  edges: GraphEdge[];
  directed_edges: GraphEdge[];
}

export interface ConceptExplanation {
  concept_id: string;
  label: string[];
  explanation: string;
}