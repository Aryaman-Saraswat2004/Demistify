import { QueryResponse, GraphData, ConceptExplanation } from '../types';

export const mockQueryResponse: QueryResponse = {
  "intent": "code_to_doc",
  "concepts": [
    {
      "concept_id": "auth_system",
      "label": ["authentication", "security", "user_management"],
      "doc_type_distribution": {
        "text": 3,
        "code": 5
      },
      "chunks": [
        {
          "id": "chunk_001",
          "content": "class AuthenticationManager {\n  constructor(config) {\n    this.config = config;\n    this.tokenStore = new TokenStore();\n  }\n\n  async authenticate(credentials) {\n    // Implementation details\n  }\n}",
          "doc_type": "code",
          "source": "auth.js",
          "file_name": "auth.js"
        },
        {
          "id": "chunk_002",
          "content": "The authentication system provides secure user login and session management. It uses JWT tokens for stateless authentication and includes features for password hashing, token refresh, and user role management.",
          "doc_type": "text",
          "source": "README.md",
          "file_name": "README.md"
        }
      ],
      "num_chunks": 8
    },
    {
      "concept_id": "data_processing",
      "label": ["data_pipeline", "transformation", "etl"],
      "doc_type_distribution": {
        "text": 2,
        "code": 4
      },
      "chunks": [
        {
          "id": "chunk_003",
          "content": "function processDataBatch(rawData) {\n  return rawData\n    .filter(item => item.isValid())\n    .map(item => transform(item))\n    .reduce((acc, item) => ({ ...acc, ...item }), {});\n}",
          "doc_type": "code",
          "source": "processor.js",
          "file_name": "processor.js"
        }
      ],
      "num_chunks": 6
    },
    {
      "concept_id": "ui_components",
      "label": ["react", "components", "frontend"],
      "doc_type_distribution": {
        "text": 1,
        "code": 7
      },
      "chunks": [
        {
          "id": "chunk_004",
          "content": "const Button = ({ children, variant = 'primary', onClick }) => {\n  const baseClasses = 'px-4 py-2 rounded-lg font-medium transition-colors';\n  const variantClasses = {\n    primary: 'bg-blue-600 text-white hover:bg-blue-700',\n    secondary: 'bg-gray-200 text-gray-800 hover:bg-gray-300'\n  };\n  \n  return (\n    <button \n      className={`${baseClasses} ${variantClasses[variant]}`}\n      onClick={onClick}\n    >\n      {children}\n    </button>\n  );\n};",
          "doc_type": "code",
          "source": "Button.jsx",
          "file_name": "Button.jsx"
        }
      ],
      "num_chunks": 8
    }
  ],
  "num_chunks": 22,
  "num_concepts": 3
};

export const mockGraphData: GraphData = {
  "intent": "code_to_doc",
  "num_concepts": 3,
  "concepts": [
    {
      "concept_id": "auth_system",
      "label": ["authentication", "security", "user_management"],
      "doc_type_distribution": {
        "text": 3,
        "code": 5
      },
      "num_chunks": 8
    },
    {
      "concept_id": "data_processing",
      "label": ["data_pipeline", "transformation", "etl"],
      "doc_type_distribution": {
        "text": 2,
        "code": 4
      },
      "num_chunks": 6
    },
    {
      "concept_id": "ui_components",
      "label": ["react", "components", "frontend"],
      "doc_type_distribution": {
        "text": 1,
        "code": 7
      },
      "num_chunks": 8
    }
  ],
  "layout": {
    "chunks": [
      {
        "concept_id": "auth_system",
        "type": "chunk",
        "chunk_index": 0,
        "chunk_meta": {
          "id": "chunk_001",
          "content": "class AuthenticationManager {\n  constructor(config) {\n    this.config = config;\n    this.tokenStore = new TokenStore();\n  }\n\n  async authenticate(credentials) {\n    // Implementation details\n  }\n}",
          "doc_type": "code",
          "source": "auth.js",
          "file_name": "auth.js"
        },
        "x": 0.2,
        "y": 0.3
      },
      {
        "concept_id": "auth_system",
        "type": "chunk",
        "chunk_index": 1,
        "chunk_meta": {
          "id": "chunk_002",
          "content": "The authentication system provides secure user login and session management.",
          "doc_type": "text",
          "source": "README.md",
          "file_name": "README.md"
        },
        "x": 0.25,
        "y": 0.35
      },
      {
        "concept_id": "data_processing",
        "type": "chunk",
        "chunk_index": 0,
        "chunk_meta": {
          "id": "chunk_003",
          "content": "function processDataBatch(rawData) {\n  return rawData\n    .filter(item => item.isValid())\n    .map(item => transform(item))\n    .reduce((acc, item) => ({ ...acc, ...item }), {});\n}",
          "doc_type": "code",
          "source": "processor.js",
          "file_name": "processor.js"
        },
        "x": 0.7,
        "y": 0.6
      },
      {
        "concept_id": "ui_components",
        "type": "chunk",
        "chunk_index": 0,
        "chunk_meta": {
          "id": "chunk_004",
          "content": "const Button = ({ children, variant = 'primary', onClick }) => {",
          "doc_type": "code",
          "source": "Button.jsx",
          "file_name": "Button.jsx"
        },
        "x": 0.5,
        "y": 0.8
      }
    ],
    "centroids": [
      {
        "concept_id": "auth_system",
        "type": "centroid",
        "x": 0.3,
        "y": 0.2
      },
      {
        "concept_id": "data_processing",
        "type": "centroid",
        "x": 0.8,
        "y": 0.5
      },
      {
        "concept_id": "ui_components",
        "type": "centroid",
        "x": 0.6,
        "y": 0.7
      }
    ]
  },
  "edges": [
    {
      "source": "auth_system",
      "target": "ui_components",
      "weight": 0.4
    },
    {
      "source": "data_processing",
      "target": "ui_components",
      "weight": 0.3
    },
    {
      "source": "auth_system",
      "target": "data_processing",
      "weight": 0.2
    }
  ],
  "directed_edges": []
};

export const mockConceptExplanations: Record<string, ConceptExplanation> = {
  "auth_system": {
    "concept_id": "auth_system",
    "label": ["authentication", "security", "user_management"],
    "explanation": "The authentication system is a comprehensive security framework that handles user login, session management, and access control. It implements JWT-based stateless authentication with features including password hashing using bcrypt, automatic token refresh, role-based access control (RBAC), and secure session handling. The system is designed to be scalable and follows security best practices to protect against common vulnerabilities like CSRF and XSS attacks."
  },
  "data_processing": {
    "concept_id": "data_processing",
    "label": ["data_pipeline", "transformation", "etl"],
    "explanation": "The data processing pipeline is responsible for extracting, transforming, and loading (ETL) data from various sources. It includes batch processing capabilities, real-time streaming support, data validation and cleaning, and efficient transformation algorithms. The system is built to handle large volumes of data while maintaining data integrity and providing monitoring and error handling throughout the pipeline."
  },
  "ui_components": {
    "concept_id": "ui_components",
    "label": ["react", "components", "frontend"],
    "explanation": "The UI components library provides a comprehensive set of reusable React components following modern design principles. It includes form elements, navigation components, data display widgets, and interactive elements. The components are built with accessibility in mind, support theming and customization, and follow consistent design patterns to ensure a cohesive user experience across the application."
  }
};