'use client'
import React, { useState, useEffect } from 'react';
import { FileUpload } from '@/components/FileUpload';
import { QueryInterface } from '@/components/QueryInterface';
import { ConceptMap } from '@/components/ConceptMap';
import { ConceptDetails } from '@/components/ConceptDetails';
import { Sidebar } from '@/components/Sidebar';
import { GraphData, ConceptExplanation, Chunk } from '../types';
import { useAuth, UserButton } from '@clerk/nextjs';
type ViewMode = 'upload' | 'query' | 'visualization';
function App() {
  const [currentView, setCurrentView] = useState<ViewMode>('upload');
  const [uploadedFiles, setUploadedFiles] = useState<File[]>([]);
  const [currentQuery, setCurrentQuery] = useState<string>('');
  const [graphData, setGraphData] = useState<GraphData | null>(null);
  const [selectedConcept, setSelectedConcept] = useState<string | null>(null);
  const [conceptExplanation, setConceptExplanation] = useState<ConceptExplanation | null>(null);
  const [showChunks, setShowChunks] = useState<boolean>(false);
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [viewMode, setViewMode] = useState<'semantic' | 'topological'>('semantic');
  // Inline error/notice state — never use alert() on the query path.
  const [queryNotice, setQueryNotice] = useState<string | null>(null);
  // Get the userId from auth() -- if null, the user is not signed in, or
  // Clerk hasn't hydrated yet. isLoaded distinguishes "still loading" from
  // "actually signed out" so we never pass a null userId to a child that
  // expects a string.
  const { isLoaded, isSignedIn, userId } = useAuth();

  // Wake the backend as early as possible. The free instance spins down after
  // 15 minutes of inactivity and takes ~50s to come back — that wait is the
  // container starting, not the app: the process itself is ready in ~0.2s now
  // that the embedder loads from a build-time cache instead of importing torch
  // (see core/models.py). The landing page fires the same ping, so by the time
  // anyone reaches this screen the wake is usually already underway; this is
  // the backstop for a direct link to /dashboard. Fire-and-forget on purpose:
  // if it fails, the real request will surface the error properly, and a
  // failed ping should never block rendering.
  useEffect(() => {
    fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/keep-alive`).catch(() => {});
  }, []);

  const handleFilesUploaded = (files: File[]) => {
    setUploadedFiles(prev => [...prev, ...files]);
  };

  const handleTextInput = (_text: string) => {
    // Notification hook only. FileUpload POSTs pasted text to /upload-text
    // itself and clears its own field; the dashboard has nothing further to
    // do, but keeps the callback so the flow stays symmetric with
    // onFilesUploaded and there's an obvious seam if this ever needs to
    // update shared state.
  };

  const hasResults = !!graphData && graphData.num_concepts > 0;

  const handleQuery = async (query: string, intent: string) => {
    setCurrentQuery(query);
    setIsLoading(true);
    setQueryNotice(null);
    try {
      const response = await fetch(`${process.env.NEXT_PUBLIC_BACKEND_URL}/graph-data`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ user_id: userId, user_query: query, intent: intent }),
      });

      if (!response.ok) {
        let detail = "There was a problem generating the concept map.";
        try {
          const body = await response.json();
          if (typeof body?.detail === 'string') detail = body.detail;
        } catch {
          // response wasn't JSON — keep the generic message
        }
        setQueryNotice(detail);
        return;
      }

      const result: GraphData = await response.json();
      setGraphData(result);

      if (result.num_concepts === 0) {
        // CLAUDE.md: never render a blank graph. Stay on the query view and
        // explain what happened instead of switching to an empty canvas.
        setQueryNotice("No matching concepts found for that query. Try rephrasing, or upload more content first.");
        return;
      }

      setCurrentView("visualization");
    } catch (error) {
      console.error("Error generating concept map:", error);
      setQueryNotice("There was a problem generating the concept map. Please try again.");
    } finally {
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
          hasQueryResponse={hasResults}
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
                {!isLoaded ? (
                  <div className="text-center text-white/60">Loading your session…</div>
                ) : userId ? (
                  <FileUpload
                    onFilesUploaded={handleFilesUploaded}
                    onTextInput={handleTextInput}
                    userId={userId}
                  />
                ) : (
                  <div className="text-center text-white/60">Please sign in to upload content.</div>
                )}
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
                {queryNotice && (
                  <div className="mb-6 flex items-start justify-between gap-4 rounded-lg border border-amber-400/40 bg-amber-400/10 px-4 py-3 text-sm text-amber-200">
                    <span>{queryNotice}</span>
                    <button
                      onClick={() => setQueryNotice(null)}
                      className="text-amber-200/70 hover:text-amber-100"
                      aria-label="Dismiss"
                    >
                      ✕
                    </button>
                  </div>
                )}
                {!isLoaded ? (
                  <div className="text-center text-white/60">Loading your session…</div>
                ) : userId ? (
                  <QueryInterface
                    userId={userId}
                    onQuery={handleQuery}
                    isLoading={isLoading}
                    uploadedFiles={uploadedFiles}
                  />
                ) : (
                  <div className="text-center text-white/60">Please sign in to run a query.</div>
                )}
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
