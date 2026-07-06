import React from 'react';
import { Upload, Search, Network, FileText, Brain } from 'lucide-react';
import { GraphData } from '@/app/types';
interface SidebarProps {
  currentView: 'upload' | 'query' | 'visualization';
  onViewChange: (view: 'upload' | 'query' | 'visualization') => void;
  uploadedFiles: File[];
  hasQueryResponse: boolean;
  graphData: GraphData | null;
  viewMode: 'semantic' | 'topological';
}


export const Sidebar: React.FC<SidebarProps> = ({ 
  currentView, 
  onViewChange, 
  uploadedFiles,
  hasQueryResponse,
  graphData,
  viewMode
}) => {
  const menuItems = [
    {
      id: 'upload' as const,
      label: 'Upload',
      icon: Upload,
      description: 'Add files & content',
      enabled: true
    },
    {
      id: 'query' as const,
      label: 'Query',
      icon: Search,
      description: 'Ask questions',
      enabled: true//uploadedFiles.length > 0
    },
    {
      id: 'visualization' as const,
      label: 'Visualize',
      icon: Network,
      description: 'Explore concepts',
      enabled: hasQueryResponse
    }
  ];
  const getTopologicalOrder = () => {
  if (!graphData) return [];

  const inDegree: Record<string, number> = {};
  const adjacencyList: Record<string, string[]> = {};

  graphData.concepts.forEach(concept => {
    inDegree[concept.concept_id] = 0;
    adjacencyList[concept.concept_id] = [];
  });

  graphData.directed_edges.forEach(edge => {
    inDegree[edge.target] += 1;
    adjacencyList[edge.source].push(edge.target);
  });

  const queue = Object.keys(inDegree).filter(node => inDegree[node] === 0);
  const sorted: string[] = [];

  while (queue.length > 0) {
    const current = queue.shift()!;
    sorted.push(current);
    for (const neighbor of adjacencyList[current]) {
      inDegree[neighbor] -= 1;
      if (inDegree[neighbor] === 0) {
        queue.push(neighbor);
      }
    }
  }

  return sorted;
};

  return (
    <div className="w-80 bg-black/20 backdrop-blur-xl border-r border-white/10 flex flex-col">
      {/* Header */}
      <div className="p-6 border-b border-white/10">
        <div className="flex items-center space-x-3">
          <div className="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
            <Brain className="w-6 h-6 text-white" />
          </div>
          <div>
            <h2 className="text-xl font-bold text-white">Demistify</h2>
            <p className="text-sm text-white/60">Concept Mapping</p>
          </div>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 p-6">
        <div className="space-y-3">
          {menuItems.map((item) => {
            const Icon = item.icon;
            const isActive = currentView === item.id;
            const isEnabled = item.enabled;
            
            return (
              <button
                key={item.id}
                onClick={() => isEnabled && onViewChange(item.id)}
                disabled={!isEnabled}
                className={`w-full text-left p-4 rounded-xl transition-all duration-200 group ${
                  isActive 
                    ? 'bg-white/10 text-white shadow-lg' 
                    : isEnabled
                    ? 'hover:bg-white/5 text-white/70 hover:text-white'
                    : 'text-white/30 cursor-not-allowed'
                }`}
              >
                <div className="flex items-center space-x-3">
                  <Icon className={`w-5 h-5 ${isActive ? 'text-blue-400' : ''}`} />
                  <div>
                    <div className="font-medium">{item.label}</div>
                    <div className="text-sm opacity-60">{item.description}</div>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      </nav>

      {/* Status */}
      <div className="p-6 border-t border-white/10">
        <div className="space-y-3 text-sm">
          {/* <div className="flex items-center justify-between text-white/60">
            <span>Files uploaded</span>
            <span className="font-medium text-white">{uploadedFiles.length}</span>
          </div> */}
          
          {hasQueryResponse && (
            <div className="flex items-center justify-between text-white/60">
              <span>Concepts found</span>
              <span className="font-medium text-blue-400">{graphData?.concepts?.length ?? 0}</span>
            </div>
          )}
        </div>
      </div>
      {viewMode === 'topological' && graphData && (
    <div className="mt-0 p-4 bg-white/5 rounded-lg text-white text-sm space-y-2 max-h-40 overflow-y-auto">
    <strong className="block text-white/80 mb-1">Topological Order</strong>
    <div className="whitespace-pre-wrap break-words">
      {getTopologicalOrder()
        .map(id => graphData.concepts.find(c => c.concept_id === id)?.label?.[0] || id)
        .join(' → ')}
    </div>
  </div>
)}

    </div>
  );
};