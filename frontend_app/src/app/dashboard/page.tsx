'use client'
import React, { useState } from 'react';
import { FileUpload } from '@/components/FileUpload';
import { QueryInterface } from '@/components/QueryInterface';
import { ConceptMap } from '@/components/ConceptMap';
import { ConceptDetails } from '@/components/ConceptDetails';
import { Sidebar } from '@/components/Sidebar';
import { mockQueryResponse} from '../data/mockData';
import { QueryResponse, GraphData, ConceptExplanation, Chunk } from '../types';
import { useAuth, UserButton } from '@clerk/nextjs';
type ViewMode = 'upload' | 'query' | 'visualization';
function App() {
  const [currentView, setCurrentView] = useState<ViewMode>('upload');
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [currentQuery, setCurrentQuery] = useState<string>('');
  const [queryResponse, setQueryResponse] = useState<QueryResponse | null>(null);
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [selectedConcept, setSelectedConcept] = useState<string | null>(null);
  const [conceptExplanation, setConceptExplanation] = useState<ConceptExplanation | null>(null);
  const [showChunks, setShowChunks] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<'semantic' | 'topological'>('semantic');
  // Get the userId from auth() -- if null, the user is not signed in
    const { isSignedIn, userId } = useAuth();

  // Protect the route by checking if the user is signed in
  // if (!isSignedIn) {
  //   return <div>Sign in to view this page</div>
  // }
  const handleFilesUploaded = (files: File[]) => {
    setUploadedFiles(prev => [...prev, ...files]);
  };

  const handleTextInput = (text: string) => {
    // In a real app, this would process the text
    // console.log('Text input received:', text);
  };

  const handleQuery = async (query: string, intent:string) => {
  setCurrentQuery(query);
  setIsLoading(true);
  try {
    const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/graph-data`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({user_id: userId, user_query: query, intent: intent }),
    });

    if (!response.ok) {
      throw new Error("Failed to generate concept map.");
    }

    const result: GraphData = await response.json();
    setQueryResponse(mockQueryResponse); 
    setGraphData(result);
    // console.log(result)
    setCurrentView("visualization");
  } catch (error) {
    console.error("Error generating concept map:", error);
    alert("There was a problem generating the concept map.");
  }
  finally {
    setIsLoading(false);
  }
};

const handleConceptClick = async (conceptId: string) => {
  setSelectedConcept(conceptId);

  const concept = graphData?.concepts.find(c => c.concept_id === conceptId);
  const relatedChunks = graphData?.layout.chunks.filter(c => c.concept_id === conceptId);

  // Set loading state before fetching
  setConceptExplanation({
    explanation: "Fetching data...",
    concept_id: conceptId,
    label: concept?.label || [],
  });

  try {
    const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/concept-summary`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        concept_id: conceptId,
        chunks: relatedChunks,
        label: concept?.label || [],
      }),
    });

    if (!response.ok) {
      throw new Error('Failed to fetch concept summary');
    }

    const data = await response.json();
    setConceptExplanation(data);
  } catch (error) {
    console.error('Error fetching explanation:', error);
    setConceptExplanation({
      explanation: "Failed to load explanation.",
      concept_id: conceptId,
      label: ["Error"],
    });
  }
};


  const handleShowChunks = () => {
    setShowChunks(true);
  };

  const handleCloseDetails = () => {
    setSelectedConcept(null);
    setConceptExplanation(null);
    setShowChunks(false);
  };

return (
  <div className="min-h-screen bg-gradient-to-br from-slate-900 via-purple-900 to-slate-900">
    <div className="flex h-screen">
      <Sidebar 
        currentView={currentView} 
        onViewChange={setCurrentView}
        uploadedFiles={uploadedFiles}
        hasQueryResponse={!!queryResponse}
        graphData={graphData}
        viewMode={viewMode}
      />
      
      <main className="flex-1 overflow-hidden">
        {currentView === 'upload' && (
          <div className="h-full w-full overflow-y-auto p-8 flex justify-center query-scroll">
            <div className="w-full max-w-4xl">
              {isSignedIn && (
                <div className="flex justify-end mb-4">
                  <UserButton />
                </div>
              )}
              <div className="text-center mb-12">
                <h1 className="text-5xl font-bold text-white mb-4">
                  Demistify
                </h1>
                <p className="text-xl text-white/70 mb-8">
                  Transform your code and documentation into interactive concept maps
                </p>
              </div>
              <FileUpload 
                onFilesUploaded={handleFilesUploaded}
                onTextInput={handleTextInput}
                userId={userId!}
              />
            </div>
          </div>
        )}

        {currentView === 'query' && (
          <div className="h-full w-full overflow-y-auto p-8 flex justify-center query-scroll">
            <div className="w-full max-w-4xl">
              {isSignedIn && (
                <div className="flex justify-end mb-4">
                  <UserButton />
                </div>
              )}
              <QueryInterface 
                userId={userId!}
                onQuery={handleQuery}
                isLoading={isLoading}
                uploadedFiles={uploadedFiles}
              />
            </div>
          </div>
        )}

        {currentView === 'visualization' && graphData && (
          <div className="h-full relative overflow-y-auto  query-scroll">
            <ConceptMap 
              graphData={graphData}
              onConceptClick={handleConceptClick}
              selectedConcept={selectedConcept}
              viewMode={viewMode}
              setViewMode={setViewMode}
            />              
            {selectedConcept && conceptExplanation && (
              <ConceptDetails
                graphData={graphData}
                concept={conceptExplanation}
                chunks={
                  graphData.layout?.chunks
                    ?.filter(chunk => chunk.concept_id === selectedConcept && chunk.chunk_meta)
                    .map(chunk => chunk.chunk_meta as Chunk) || []
                }
                showChunks={showChunks}
                onShowChunks={handleShowChunks}
                onClose={handleCloseDetails}
              />
            )}
          </div>
        )}
      </main>
    </div>
  </div>
);
}

export default App;