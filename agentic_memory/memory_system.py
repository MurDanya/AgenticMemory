import keyword
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
import uuid
from datetime import datetime
from .llm_controller import LLMController
from .retrievers import ChromaRetriever
import json
import logging
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import os
from abc import ABC, abstractmethod
from transformers import AutoModel, AutoTokenizer
from nltk.tokenize import word_tokenize
import pickle
from pathlib import Path
from litellm import completion
import time

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class AgenticMemoryConfig:
    """Single place for memory policy constants (top-k sizes, caps, etc.)."""

    # How many recent retrieved items to show the LLM in prompts (gate/consolidation).
    recent_prompt_max_items: int = 6

    # Memory gate: maximum number of new notes to propose per user message.
    memory_gate_max_entries: int = 4

    # How many items to include in the context block.
    context_important_max_items: int = 5
    context_extra_max_items: int = 10

    # Retrieval settings.
    retrieve_overfetch: int = 40

    # search_agentic settings.
    search_seed_overfetch: int = 20
    neighbors_per_seed: int = 3


class MemoryNote:
    """A memory note that represents a single unit of information in the memory system.
    
    This class encapsulates all metadata associated with a memory, including:
    - Core content and identifiers
    - Temporal information (creation and access times)
    - Semantic metadata (keywords, context, tags)
    - Relationship data (links to other memories)
    - Usage statistics (retrieval count)
    - Evolution tracking (history of changes)
    """
    
    def __init__(self, 
                 content: str,
                 id: Optional[str] = None,
                 keywords: Optional[List[str]] = None,
                 links: Optional[Dict] = None,
                 timestamp: Optional[str] = None,
                 last_accessed: Optional[str] = None,
                 context: Optional[str] = None,
                 category: Optional[str] = None,
                 tags: Optional[List[str]] = None):
        """Initialize a new memory note with its associated metadata.
        
        Args:
            content (str): The main text content of the memory
            id (Optional[str]): Unique identifier for the memory. If None, a UUID will be generated
            keywords (Optional[List[str]]): Key terms extracted from the content
            links (Optional[Dict]): References to related memories
            timestamp (Optional[str]): Creation time in format YYYYMMDDHHMM
            last_accessed (Optional[str]): Last access time in format YYYYMMDDHHMM
            context (Optional[str]): The broader context or domain of the memory
            category (Optional[str]): Classification category
            tags (Optional[List[str]]): Additional classification tags
        """
        # Core content and ID
        self.content = content
        self.id = id or str(uuid.uuid4())
        
        # Semantic metadata
        self.keywords = keywords or []
        self.links = links or []
        self.context = context or "General"
        self.category = category or "Uncategorized"
        self.tags = tags or []
        
        # Temporal information
        current_time = datetime.now().strftime("%Y%m%d%H%M")
        self.timestamp = timestamp or current_time
        self.last_accessed = last_accessed or current_time


class AgenticMemorySystem:
    """Core memory system that manages memory notes and their evolution.
    
    This system provides:
    - Memory creation, retrieval, update, and deletion
    - Content analysis and metadata extraction
    - Memory evolution and relationship management
    - Hybrid search capabilities
    """
    
    def __init__(self, 
                 model_name: str = 'all-MiniLM-L6-v2',
                 llm_backend: str = "openai",
                 llm_model: str = "gpt-4o-mini",
                 evo_threshold: int = 100,
                 api_key: Optional[str] = None,
                 eliza_client_id: Optional[str] = None,
                 eliza_client_secret: Optional[str] = None,
                 eliza_handle: Optional[str] = None,
                 config: Optional[AgenticMemoryConfig] = None):  
        """Initialize the memory system.
        
        Args:
            model_name: Name of the sentence transformer model
            llm_backend: LLM backend to use (openai/ollama/eliza)
            llm_model: Name of the LLM model
            evo_threshold: Number of memories before triggering evolution
            api_key: API key for the LLM service (not used for eliza backend)
        """
        self.memories = {}
        self.model_name = model_name
        self.config = config or AgenticMemoryConfig()
        self._debug_enabled = False
        # Initialize ChromaDB retriever with empty collection
        try:
            # First try to reset the collection if it exists
            temp_retriever = ChromaRetriever(collection_name="memories",model_name=self.model_name)
            temp_retriever.client.reset()
        except Exception as e:
            logger.warning(f"Could not reset ChromaDB collection: {e}")
            
        # Create a fresh retriever instance
        self.retriever = ChromaRetriever(collection_name="memories",model_name=self.model_name)
        
        # Initialize LLM controller
        self.llm_controller = LLMController(
            llm_backend,
            llm_model,
            api_key,
            eliza_client_id=eliza_client_id,
            eliza_client_secret=eliza_client_secret,
            eliza_handle=eliza_handle,
        )
        self.evo_cnt = 0
        self.evo_threshold = evo_threshold

        # Evolution system prompt
        self._evolution_system_prompt = '''
You are an AI memory evolution agent responsible for managing and evolving a knowledge base.
Analyze the the new memory note according to keywords and context, also with their several nearest neighbors memory.
Make decisions about its evolution.  

The new memory context:
{context}
content: {content}
keywords: {keywords}

The nearest neighbors memories:
{nearest_neighbors_memories}

Based on this information, determine:
1. Should this memory be evolved? Consider its relationships with other memories.
2. What specific actions should be taken (strengthen, update_neighbor)?
    2.1 If choose to strengthen the connection, which memory should it be connected to? Can you give the updated tags of this memory?
    2.2 If choose to update_neighbor, you can update the context and tags of these memories based on the understanding of these memories. If the context and the tags are not updated, the new context and tags should be the same as the original ones. Generate the new context and tags in the sequential order of the input neighbors.
Tags should be determined by the content of these characteristic of these memories, which can be used to retrieve them later and categorize them.
Note that the length of new_tags_neighborhood must equal the number of input neighbors, and the length of new_context_neighborhood must equal the number of input neighbors.
The number of neighbors is {neighbor_number}.
Return your decision in JSON format with the following structure:
{{
    "should_evolve": True or False,
    "actions": ["strengthen", "update_neighbor"],
    "suggested_connections": ["neighbor_memory_ids"],
    "tags_to_update": ["tag_1",..."tag_n"], 
    "new_context_neighborhood": ["new context",...,"new context"],
    "new_tags_neighborhood": [["tag_1",...,"tag_n"],...["tag_1",...,"tag_n"]],
}}
'''
        
    def analyze_content(self, content: str) -> Dict:            
        """Analyze content using LLM to extract semantic metadata.
        
        Uses a language model to understand the content and extract:
        - Keywords: Important terms and concepts
        - Context: Overall domain or theme
        - Tags: Classification categories
        
        Args:
            content (str): The text content to analyze
            
        Returns:
            Dict: Contains extracted metadata with keys:
                - keywords: List[str]
                - context: str
                - tags: List[str]
        """
        prompt = """Generate a structured analysis of the following content by:
            1. Identifying the most salient keywords (focus on nouns, verbs, and key concepts)
            2. Extracting core themes and contextual elements
            3. Creating relevant categorical tags

            Format the response as a JSON object:
            {
                "keywords": [
                    // several specific, distinct keywords that capture key concepts and terminology
                    // Order from most to least important
                    // Don't include keywords that are the name of the speaker or time
                    // At least three keywords, but don't be too redundant.
                ],
                "context": 
                    // one sentence summarizing:
                    // - Main topic/domain
                    // - Key arguments/points
                    // - Intended audience/purpose
                ,
                "tags": [
                    // several broad categories/themes for classification
                    // Include domain, format, and type tags
                    // At least three tags, but don't be too redundant.
                ]
            }

            Content for analysis:
            """ + content
        try:
            response = self.llm_controller.llm.get_completion(prompt, response_format={"type": "json_schema", "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "keywords": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "context": {
                                    "type": "string",
                                },
                                "tags": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                }
                            }
                        }
                    }})
            return json.loads(response)
        except Exception as e:
            print(f"Error analyzing content: {e}")
            return {"keywords": [], "context": "General", "tags": []}

    # ---------------- debug helpers ----------------
    def set_debug(self, enabled: bool = True) -> None:
        """Enable/disable verbose debug prints for intermediate artifacts."""
        self._debug_enabled = bool(enabled)

    def _dbg(self, msg: str) -> None:
        if getattr(self, "_debug_enabled", False):
            print(msg)

    def add_note(self, content: str, time: str = None, **kwargs) -> str:
        """Add a new memory note"""
        # Create MemoryNote without llm_controller
        if time is not None:
            kwargs['timestamp'] = time
        note = MemoryNote(content=content, **kwargs)

        # Fill semantic metadata if not provided
        try:
            analysis = self.analyze_content(note.content)
            if not note.keywords:
                note.keywords = analysis.get("keywords", []) or []
            if not note.tags:
                note.tags = analysis.get("tags", []) or []
            if not note.context or note.context == "General":
                note.context = analysis.get("context", "General") or "General"
        except Exception as e:
            logger.warning(f"Failed to analyze content for note {note.id}: {e}")
        
        # Update retriever with all documents
        evo_label, note = self.process_memory(note)
        self.memories[note.id] = note
        
        # Add to ChromaDB with complete metadata
        metadata = {
            "id": note.id,
            "content": note.content,
            "keywords": note.keywords,
            "links": note.links,
            "timestamp": note.timestamp,
            "last_accessed": note.last_accessed,
            "context": note.context,
            "category": note.category,
            "tags": note.tags
        }
        self.retriever.add_document(note.content, metadata, note.id)
        
        if evo_label:
            self.evo_cnt += 1
            if self.evo_cnt % self.evo_threshold == 0:
                self.consolidate_memories()
        return note.id
    
    def consolidate_memories(self):
        """Consolidate memories: update retriever with new documents"""
        # Reset ChromaDB collection (avoid duplicate re-adds)
        try:
            self.retriever.client.reset()
        except Exception as e:
            logger.warning(f"Could not reset ChromaDB client during consolidation: {e}")
        self.retriever = ChromaRetriever(collection_name="memories", model_name=self.model_name)
        
        # Re-add all memory documents with their complete metadata
        for memory in self.memories.values():
            metadata = {
                "id": memory.id,
                "content": memory.content,
                "keywords": memory.keywords,
                "links": memory.links,
                "timestamp": memory.timestamp,
                "last_accessed": memory.last_accessed,
                "context": memory.context,
                "tags": memory.tags
            }
            self.retriever.add_document(memory.content, metadata, memory.id)
    
    def find_related_memories(self, query: str, k: int = 5) -> Tuple[str, List[str]]:
        """Find related memories using ChromaDB retrieval"""
        if not self.memories:
            return "", []
            
        try:
            # Get results from ChromaDB
            results = self.retriever.search(query, k)
            
            # Convert to list of memories
            memory_str = ""
            neighbor_ids: List[str] = []
            
            if 'ids' in results and results['ids'] and len(results['ids']) > 0 and len(results['ids'][0]) > 0:
                for i, doc_id in enumerate(results['ids'][0]):
                    # Get metadata from ChromaDB results
                    if i < len(results['metadatas'][0]):
                        metadata = results['metadatas'][0][i]
                        # Format memory string
                        memory_str += (
                            f"memory id:{doc_id}\t"
                            f"talk start time:{metadata.get('timestamp', '')}\t"
                            f"memory content: {metadata.get('content', '')}\t"
                            f"memory context: {metadata.get('context', '')}\t"
                            f"memory keywords: {str(metadata.get('keywords', []))}\t"
                            f"memory tags: {str(metadata.get('tags', []))}\n"
                        )
                        neighbor_ids.append(doc_id)
                    
            return memory_str, neighbor_ids
        except Exception as e:
            logger.error(f"Error in find_related_memories: {str(e)}")
            return "", []

    def find_related_memories_raw(self, query: str, k: int = 5) -> str:
        """Find related memories using ChromaDB retrieval in raw format"""
        if not self.memories:
            return ""
            
        # Get results from ChromaDB
        results = self.retriever.search(query, k)
        
        # Convert to list of memories
        memory_str = ""
        
        if 'ids' in results and results['ids'] and len(results['ids']) > 0:
            for i, doc_id in enumerate(results['ids'][0][:k]):
                if i < len(results['metadatas'][0]):
                    # Get metadata from ChromaDB results
                    metadata = results['metadatas'][0][i]
                    
                    # Add main memory info
                    memory_str += f"talk start time:{metadata.get('timestamp', '')}\tmemory content: {metadata.get('content', '')}\tmemory context: {metadata.get('context', '')}\tmemory keywords: {str(metadata.get('keywords', []))}\tmemory tags: {str(metadata.get('tags', []))}\n"
                    
                    # Add linked memories if available
                    links = metadata.get('links', [])
                    j = 0
                    for link_id in links:
                        if link_id in self.memories and j < k:
                            neighbor = self.memories[link_id]
                            memory_str += f"talk start time:{neighbor.timestamp}\tmemory content: {neighbor.content}\tmemory context: {neighbor.context}\tmemory keywords: {str(neighbor.keywords)}\tmemory tags: {str(neighbor.tags)}\n"
                            j += 1
                            
        return memory_str

    def read(self, memory_id: str) -> Optional[MemoryNote]:
        """Retrieve a memory note by its ID.
        
        Args:
            memory_id (str): ID of the memory to retrieve
            
        Returns:
            MemoryNote if found, None otherwise
        """
        return self.memories.get(memory_id)
    
    def update(self, memory_id: str, **kwargs) -> bool:
        """Update a memory note.
        
        Args:
            memory_id: ID of memory to update
            **kwargs: Fields to update
            
        Returns:
            bool: True if update successful
        """
        if memory_id not in self.memories:
            return False
            
        note = self.memories[memory_id]
        
        # Update fields
        for key, value in kwargs.items():
            if hasattr(note, key):
                setattr(note, key, value)
                
        # Update in ChromaDB
        metadata = {
            "id": note.id,
            "content": note.content,
            "keywords": note.keywords,
            "links": note.links,
            "timestamp": note.timestamp,
            "last_accessed": note.last_accessed,
            "context": note.context,
            "category": note.category,
            "tags": note.tags
        }
        
        # Delete and re-add to update
        self.retriever.delete_document(memory_id)
        self.retriever.add_document(document=note.content, metadata=metadata, doc_id=memory_id)
        
        return True
    
    def delete(self, memory_id: str) -> bool:
        """Delete a memory note by its ID.
        
        Args:
            memory_id (str): ID of the memory to delete
            
        Returns:
            bool: True if memory was deleted, False if not found
        """
        if memory_id in self.memories:
            # Delete from ChromaDB
            self.retriever.delete_document(memory_id)
            # Delete from local storage
            del self.memories[memory_id]
            return True
        return False

    # ------------------------------------------------------------------
    # Agentic write policy (moved from notebook agent into memory system)
    # ------------------------------------------------------------------
    def _extract_json_substring(self, s: str) -> Optional[str]:
        """Extract the first balanced {...} JSON substring from a string."""
        if not isinstance(s, str):
            return None
        start = s.find("{")
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    return s[start : i + 1]
        return None

    def _build_memory_gate_prompt(self, user_message: str, recent_memories: List[Dict[str, Any]]) -> str:
        recent_block = "\n".join(
            [f"- {m.get('content','')}" for m in (recent_memories or [])[: self.config.recent_prompt_max_items]]
        ) or "(empty)"
        return f"""
You manage the agent's long-term memory.

User message:
\"\"\"{user_message}\"\"\"

Recently retrieved relevant memories:
{recent_block}

Task: extract durable facts/preferences worth storing for future turns.
If there is nothing worth saving, return an empty entries list.

Requirements for entries:
- Maximum {self.config.memory_gate_max_entries} notes.
- Each note is atomic (one fact/preference), no filler, do not quote the user verbatim.
- Write in a neutral form that is useful later.
- Write the note content in Russian (so it matches the rest of the memory base).
- Do NOT store: greetings, small talk, questions to the assistant, one-off tasks, transient reasoning, drafts, formatting.
- Do NOT duplicate: if it is already present in the recent memories block, do not add it again.
- Do NOT store secrets/sensitive data: passwords, tokens, keys, client_secret, document numbers. If present — ignore.

Return STRICT JSON (no extra text) of the form:
{{
  "entries": [
    {{"content": "string", "tags": ["tags"]}}
  ]
}}
""".strip()

    def propose_memory_entries(self, user_message: str, recent_memories: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ask LLM whether to remember anything from the user message."""
        prompt = self._build_memory_gate_prompt(user_message, recent_memories)
        try:
            raw = self.llm_controller.get_completion(
                prompt,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "memory_gate",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "entries": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "content": {"type": "string"},
                                        "tags": {"type": "array", "items": {"type": "string"}},
                                    },
                                    # IMPORTANT: for strict JSON schema, 'required' must include
                                    # every key in properties (provider validation).
                                    # Use an empty list of tags if no tags are needed.
                                    "required": ["content", "tags"],
                                    "additionalProperties": False,
                                },
                            },
                        },
                        "required": ["entries"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                }},
                temperature=0.2,
            )
        except Exception as e:
            logger.warning(f"propose_memory_entries: LLM call failed: {e}")
            if getattr(self, "_debug_enabled", False):
                import traceback
                self._dbg("[memory] propose_memory_entries exception:\n" + traceback.format_exc())
            return []

        json_text = self._extract_json_substring(raw) or raw
        try:
            data = json.loads(json_text)
        except Exception:
            logger.warning("propose_memory_entries: cannot parse JSON response")
            return []

        if not isinstance(data, dict):
            return []
        entries = data.get("entries", [])
        if not isinstance(entries, list):
            return []

        cleaned: List[Dict[str, Any]] = []
        for e in entries:
            if not isinstance(e, dict):
                continue
            content = (e.get("content") or "").strip()
            if not content:
                continue
            tags = [t.strip() for t in (e.get("tags") or []) if isinstance(t, str) and t.strip()]
            cleaned.append({"content": content, "tags": tags})
            if len(cleaned) >= self.config.memory_gate_max_entries:
                break
        return cleaned

    def add_memory_entry(self, content: str, tags: Optional[List[str]] = None, category: str = "note") -> Optional[str]:
        """Add a single memory entry with normalized tags."""
        content = (content or "").strip()
        if not content:
            return None
        tags = tags or []
        normalized_tags = [t.strip() for t in tags if isinstance(t, str) and t.strip()]
        if "memory_entry" not in normalized_tags:
            normalized_tags.append("memory_entry")
        nid = self.add_note(content=content, tags=normalized_tags, category=category)
        self._dbg(f"[memory] add_memory_entry: id={nid} tags={normalized_tags} content={content!r}")
        return nid

    def ingest_user_message(
        self,
        user_message: str,
        k_recent: Optional[int] = 6,
        recent_context: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Run memory-gate and store any proposed entries for this user message.
        
        If `recent_context` is provided, it will be used as-is (no extra retrieval).
        """
        if recent_context is None:
            if k_recent is None:
                k_recent = self.config.recent_prompt_max_items
            try:
                recent_context = self.search_agentic(user_message, k=k_recent) or []
            except Exception:
                recent_context = []

        self._dbg(f"[memory] ingest_user_message: user_message={user_message!r}")
        self._dbg(f"[memory] ingest_user_message: recent_context_ids={[m.get('id') for m in (recent_context or [])]}")
        proposals = self.propose_memory_entries(user_message, recent_context)
        self._dbg(f"[memory] ingest_user_message: proposals={proposals}")
        new_ids: List[str] = []
        for entry in proposals:
            nid = self.add_memory_entry(entry.get("content"), entry.get("tags"))
            if nid:
                new_ids.append(nid)
        self._dbg(f"[memory] ingest_user_message: new_ids={new_ids}")
        return new_ids

    def retrieve_relevant(self, query: str, k: int = 8, overfetch: Optional[int] = None) -> List[Dict[str, Any]]:
        """Retrieve relevant memories for a query with simple content dedup."""
        if overfetch is None:
            overfetch = self.config.retrieve_overfetch
        try:
            candidates = self.search_agentic(query, k=max(overfetch, k)) or []
        except Exception as e:
            logger.warning(f"retrieve_relevant: search_agentic failed: {e}")
            candidates = []

        deduped: List[Dict[str, Any]] = []
        seen: set[str] = set()
        for r in candidates:
            content = (r.get("content") or "").strip()
            if not content or content in seen:
                continue
            deduped.append(r)
            seen.add(content)
            if len(deduped) >= k:
                break
        self._dbg(f"[memory] retrieve_relevant: query={query!r} ids={[m.get('id') for m in deduped]}")
        return deduped

    def build_context_block(self, memories: List[Dict[str, Any]], max_context_chars: int = 10_000) -> str:
        """Format retrieved memories into a short context block for the assistant."""
        memory_lines: List[str] = []
        extra_lines: List[str] = []
        for m in memories or []:
            tags = m.get("tags", []) or []
            content = (m.get("content") or "").strip()
            if not content:
                continue
            if "memory_entry" in tags or "fact" in tags:
                memory_lines.append(f"- {content}")
            else:
                extra_lines.append(f"- {content}")

        # If there are more important memories than the "important" section can fit,
        # spill the overflow into "additional context" so it still has a chance to be seen.
        important_cap = self.config.context_important_max_items
        extra_cap = self.config.context_extra_max_items

        important_primary = memory_lines[:important_cap] if important_cap > 0 else []
        important_overflow = memory_lines[important_cap:] if important_cap > 0 else list(memory_lines)
        extra_combined = important_overflow + extra_lines

        parts: List[str] = []
        if important_primary:
            parts.append("Important memories:")
            parts.extend(important_primary)
        if extra_combined:
            parts.append("Additional context:")
            if extra_cap > 0:
                parts.extend(extra_combined[:extra_cap])

        context_block = "\n".join(parts)
        if len(context_block) > max_context_chars:
            context_block = context_block[: max_context_chars - 3] + "..."
        self._dbg(
            f"[memory] build_context_block: important={len(important_primary)} overflow={len(important_overflow)} extra={len(extra_lines)} chars={len(context_block)}"
        )
        if getattr(self, "_debug_enabled", False):
            self._dbg("[memory] build_context_block:\n" + context_block)
        return context_block

    def _build_consolidator_prompt(
        self,
        new_entries: List[Dict[str, Any]],
        agent_response: str,
        recent_memories: List[Dict[str, Any]],
    ) -> str:
        entries_block = "\n".join(
            [
                f"- id={e.get('id','<no-id>')}\tcontent={e.get('content','')}"
                for e in (new_entries or [])
            ]
        ) or "(empty)"

        recent_slice = (recent_memories or [])[: self.config.recent_prompt_max_items]
        recent_block = "\n".join(
            [
                " | ".join(
                    [
                        f"id={m.get('id','<no-id>')}",
                        f"tags={m.get('tags', [])}",
                        f"timestamp={m.get('timestamp','')}",
                        f"content={m.get('content','')}",
                    ]
                )
                for m in recent_slice
            ]
        ) or "(empty)"

        allowed_ids = [e.get("id") for e in (new_entries or []) if e.get("id")] + [
            m.get("id") for m in recent_slice if m.get("id")
        ]
        allowed_ids_block = ", ".join(allowed_ids) or "(none)"

        return (
            "You are the long-term memory manager. Your job is to keep memory compact, "
            "non-contradictory, and useful for future responses.\n\n"
            f"New notes (just added):\n{entries_block}\n\n"
            f"The agent answered the user: \"{agent_response}\"\n\n"
            "Memory context (may contain duplicates/older versions/mistakes):\n"
            f"{recent_block}\n\n"
            f"Allowed ids for actions (must NOT reference any other ids): {allowed_ids_block}\n\n"
            "By default, all notes stay as-is (KEEP). "
            "Return actions ONLY for notes that should be changed/deleted/merged.\n\n"
            "Return valid JSON with no extra text:\n"
            "{\n"
            "  \"actions\": [\n"
            "    {\n"
            "      \"id\": \"<allowed id>\",\n"
            "      \"action\": \"DELETE|TAG:<tag>|SUMMARIZE:<short>|MERGE_INTO:<target_id>\",\n"
            "      \"merged_content\": \"\"\n"
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Rules:\n"
            "- You may propose actions for both new notes and context notes.\n"
            "- If a note is irrelevant/noise — DELETE.\n"
            "- If a note duplicates another — MERGE_INTO:<id> (choose the canonical id). "
            "MERGE_INTO means: merge content/tags/links into the target note and delete the source note.\n"
            "- For SUMMARIZE and merged_content, write the resulting text in Russian.\n"
            "- For MERGE_INTO: fill merged_content with the new canonical text of the TARGET note (target_id),\n"
            "  which merges the meaning of both notes (prefer shorter if possible). For other actions keep merged_content=\"\".\n"
            "- Use SUMMARIZE to shorten a note without losing meaning.\n"
            "- Prefer MERGE_INTO over DELETE when information should not be lost.\n"
        )

    def consolidate_new_entries(
        self,
        new_ids: List[str],
        agent_response: str,
        recent_memories: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Ask LLM how to post-process newly added entries."""
        if not new_ids:
            return []

        new_entries: List[Dict[str, Any]] = []
        for nid in new_ids:
            mem_obj = self.read(nid)
            content = getattr(mem_obj, "content", "") if mem_obj else ""
            new_entries.append({"id": nid, "content": content})

        prompt = self._build_consolidator_prompt(new_entries, agent_response, recent_memories)
        if getattr(self, "_debug_enabled", False):
            self._dbg("[memory] consolidator prompt:\n" + prompt)
        try:
            raw = self.llm_controller.get_completion(
                prompt,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "memory_consolidator",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "actions": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "action": {"type": "string"},
                                        "merged_content": {"type": "string"},
                                    },
                                    # Provider validates strict schemas: required must include all properties keys.
                                    "required": ["id", "action", "merged_content"],
                                    "additionalProperties": False,
                                },
                            }
                        },
                        "required": ["actions"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                }},
                temperature=0.2,
            )
        except Exception as e:
            logger.warning(f"consolidate_new_entries: LLM call failed: {e}")
            return []

        json_text = self._extract_json_substring(raw) or raw
        try:
            parsed = json.loads(json_text)
        except Exception:
            logger.warning("consolidate_new_entries: cannot parse JSON response")
            return []

        acts = parsed.get("actions", []) if isinstance(parsed, dict) else []
        out: List[Dict[str, Any]] = []
        for a in acts:
            if not isinstance(a, dict):
                continue
            aid = a.get("id")
            act = a.get("action")
            merged_content = a.get("merged_content", "")
            if aid and act:
                out.append({"id": aid, "action": act, "merged_content": merged_content})
        self._dbg(f"[memory] consolidate_new_entries: actions={out}")
        return out

    def apply_consolidation_actions(
        self,
        actions: List[Dict[str, Any]],
        allowed_ids: Optional[set[str]] = None,
    ) -> None:
        """Apply consolidator actions to the memory store.
        
        If allowed_ids is provided, ignore any action referencing an id outside this set.
        """
        for a in actions or []:
            nid = a.get("id")
            act = a.get("action", "")
            merged_content = a.get("merged_content", "")
            if not nid or not act:
                continue
            if allowed_ids is not None and nid not in allowed_ids:
                continue

            if act == "KEEP":
                continue

            if act == "DELETE":
                self._dbg(f"[memory] apply_action: DELETE id={nid}")
                self.delete(nid)
                continue

            if act.startswith("TAG:"):
                tag = act.split(":", 1)[1]
                # 'confirmed' tag is not used/supported; ignore if requested.
                if tag.strip().lower() == "confirmed":
                    continue
                self._dbg(f"[memory] apply_action: TAG id={nid} tag={tag!r}")
                full = self.read(nid)
                if not full:
                    continue
                tags = list(set((getattr(full, "tags", []) or []) + [tag]))
                self.update(nid, tags=tags)
                continue

            if act.startswith("MERGE_INTO:"):
                target = act.split(":", 1)[1] if ":" in act else None
                if not target:
                    continue
                if allowed_ids is not None and target not in allowed_ids:
                    continue
                src = self.read(nid)
                dst = self.read(target)
                if not src or not dst:
                    continue
                self._dbg(f"[memory] apply_action: MERGE_INTO src={nid} dst={target}")
                if nid == target:
                    continue

                # Keep destination as canonical; merge content + tags + keywords + links, then remove source.
                src_content = (getattr(src, "content", "") or "").strip()
                dst_content = (getattr(dst, "content", "") or "").strip()
                merged_content_from_llm = (merged_content or "").strip()
                merged_content_fallback = dst_content
                if src_content:
                    # Avoid trivial duplicates.
                    if not merged_content_fallback:
                        merged_content_fallback = src_content
                    elif src_content not in merged_content_fallback:
                        merged_content_fallback = merged_content_fallback.rstrip() + "\n" + src_content
                final_content = merged_content_from_llm or merged_content_fallback

                dst_tags = set(getattr(dst, "tags", []) or [])
                src_tags = set(getattr(src, "tags", []) or [])
                dst_tags.update(src_tags)

                dst_keywords = set(getattr(dst, "keywords", []) or [])
                src_keywords = set(getattr(src, "keywords", []) or [])
                dst_keywords.update(src_keywords)

                def _as_links(x: Any) -> List[str]:
                    if not x:
                        return []
                    if isinstance(x, list):
                        return [str(v) for v in x if v]
                    if isinstance(x, dict):
                        return [str(v) for v in x.keys() if v]
                    return [str(x)]

                dst_links = set(_as_links(getattr(dst, "links", None)))
                src_links = set(_as_links(getattr(src, "links", None)))
                merged_links = dst_links | src_links
                # Drop self-references and links to deleted source.
                merged_links.discard(target)
                merged_links.discard(nid)

                self.update(
                    target,
                    content=final_content,
                    tags=list(dst_tags),
                    keywords=list(dst_keywords),
                    links=list(merged_links),
                )

                # Rewrite links in other notes pointing to src -> dst (avoid dangling links).
                for other_id, other in list(self.memories.items()):
                    if other_id == nid:
                        continue
                    links = _as_links(getattr(other, "links", None))
                    if nid not in links:
                        continue
                    new_links: List[str] = []
                    seen: set[str] = set()
                    for lid in links:
                        if lid == nid:
                            lid = target
                        if not lid or lid == other_id:
                            continue
                        if lid in seen:
                            continue
                        seen.add(lid)
                        new_links.append(lid)
                    self.update(other_id, links=new_links)

                self.delete(nid)
                continue

            if act.startswith("SUMMARIZE:"):
                summ = act.split(":", 1)[1].strip()
                full = self.read(nid)
                if not full:
                    continue
                new_content = summ or getattr(full, "content", "")
                self._dbg(f"[memory] apply_action: SUMMARIZE id={nid} new_content={new_content!r}")
                self.update(nid, content=new_content)
                continue

    def consolidate_after_response(
        self,
        new_ids: List[str],
        agent_response: str,
        user_message: str,
        k_recent: Optional[int] = 6,
        recent_context: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Convenience wrapper: ask consolidator and apply actions.
        
        If `recent_context` is provided, it will be used as-is (no extra retrieval).
        """
        if not new_ids:
            return []
        if recent_context is None:
            if k_recent is None:
                k_recent = self.config.recent_prompt_max_items
            try:
                recent_context = self.search_agentic(user_message, k=k_recent) or []
            except Exception:
                recent_context = []
        self._dbg(f"[memory] consolidate_after_response: new_ids={new_ids}")
        self._dbg(f"[memory] consolidate_after_response: recent_context_ids={[m.get('id') for m in (recent_context or [])]}")
        actions = self.consolidate_new_entries(new_ids, agent_response, recent_context)
        allowed_ids = set(new_ids) | {m.get("id") for m in (recent_context or []) if m.get("id")}
        self.apply_consolidation_actions(actions, allowed_ids=allowed_ids)
        return actions
    
    def _search_raw(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Internal search method that returns raw results from ChromaDB.
        
        This is used internally by the memory evolution system to find
        related memories for potential evolution.
        
        Args:
            query (str): The search query text
            k (int): Maximum number of results to return
            
        Returns:
            List[Dict[str, Any]]: Raw search results from ChromaDB
        """
        results = self.retriever.search(query, k)
        return [{'id': doc_id, 'score': score} 
                for doc_id, score in zip(results['ids'][0], results['distances'][0])]
                
    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Search for memories using a hybrid retrieval approach."""
        # Get results from ChromaDB (only do this once)
        search_results = self.retriever.search(query, k)
        memories = []
        
        # Process ChromaDB results
        for i, doc_id in enumerate(search_results['ids'][0]):
            memory = self.memories.get(doc_id)
            if memory:
                memories.append({
                    'id': doc_id,
                    'content': memory.content,
                    'context': memory.context,
                    'keywords': memory.keywords,
                    'score': search_results['distances'][0][i]
                })
        
        return memories[:k]
    
    def _search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """Backward-compatible alias for :meth:`search`.
        
        NOTE: The previous implementation mixed dict results from ChromaDB with
        list-based expectations and could not work reliably. Keeping a thin
        wrapper prevents breakage for older callers.
        """
        return self.search(query, k)

    def search_agentic(self, query: str, k: int = 20) -> List[Dict[str, Any]]:
        """Search for memories using ChromaDB retrieval + link expansion.
        
        The returned list is capped by ``k`` and contains:
        - seed results from the retriever (``is_neighbor=False``)
        - optionally, a small number of linked neighbor notes (``is_neighbor=True``)
        
        Practical default strategy:
        - Overfetch top-N seeds from the vector retriever.
        - Interleave: seed -> its neighbors -> next seed ...
        - Cap neighbors to avoid flooding the context with graph expansions.
        """
        if not self.memories:
            return []
            
        try:
            # ----------------------- Tuning knobs (single place) -----------------------
            # Max returned items (seeds + neighbors)
            max_total = max(0, int(k))
            if max_total == 0:
                return []

            # Overfetch to allow filtering & controlled neighbor expansion.
            seed_overfetch = self.config.search_seed_overfetch
            seed_k = max(seed_overfetch, max_total)

            # Neighbor policy:
            # User preference: always try to add up to N linked neighbors per seed.
            neighbors_per_seed = self.config.neighbors_per_seed
            max_neighbors_total = max_total

            # Neighbor relevance filter (absolute, independent of overfetch list):
            # Compute cosine similarity between the query and neighbor content and keep
            # only neighbors above this threshold.
            #
            # Set to None to disable filtering (take neighbors purely by link order/caps).
            neighbor_similarity_threshold: Optional[float] = None
            # -------------------------------------------------------------------------

            # Get seed results from ChromaDB
            results = self.retriever.search(query, seed_k)
            
            seeds: List[Dict[str, Any]] = []
            seen_seed_ids: set[str] = set()
            seen_seed_contents: set[str] = set()
            seed_distance_by_id: Dict[str, float] = {}
            
            # Check if we have valid results
            if ('ids' not in results or not results['ids'] or 
                len(results['ids']) == 0 or len(results['ids'][0]) == 0):
                return []
                
            ids = results['ids'][0]
            metadatas = results.get('metadatas', [[]])[0] if results.get('metadatas') else []
            distances = results.get('distances', [[]])[0] if results.get('distances') else []

            for i, doc_id in enumerate(ids):
                if doc_id in seen_seed_ids:
                    continue
                metadata = metadatas[i] if i < len(metadatas) else {}
                content = (metadata.get('content', '') or '').strip()
                if not content or content in seen_seed_contents:
                    continue

                seed = {
                    'id': doc_id,
                    'content': content,
                    'context': metadata.get('context', ''),
                    'keywords': metadata.get('keywords', []),
                    'tags': metadata.get('tags', []),
                    'links': metadata.get('links', []),
                    'timestamp': metadata.get('timestamp', ''),
                    # 'category': metadata.get('category', 'Uncategorized'),
                    'is_neighbor': False
                }
                if i < len(distances):
                    seed['score'] = distances[i]
                    if isinstance(distances[i], (int, float)):
                        seed_distance_by_id[doc_id] = float(distances[i])

                seeds.append(seed)
                seen_seed_ids.add(doc_id)
                seen_seed_contents.add(content)

            out: List[Dict[str, Any]] = []
            neighbors_added = 0
            final_seen_ids: set[str] = set()
            final_seen_contents: set[str] = set()

            # Pre-compute query embedding once for neighbor similarity filtering.
            query_vec: Optional[np.ndarray] = None
            if neighbor_similarity_threshold is not None:
                try:
                    q_emb = self.retriever.embedding_function([query])[0]
                    query_vec = np.asarray(q_emb, dtype=float).reshape(1, -1)
                except Exception as exc:
                    logger.warning(f"Could not compute query embedding for neighbor filtering: {exc}")
                    query_vec = None

            for seed_idx, seed in enumerate(seeds):
                if len(out) >= max_total:
                    break

                sid = seed.get('id')
                scontent = (seed.get('content', '') or '').strip()
                if not sid or not scontent:
                    continue
                if sid in final_seen_ids or scontent in final_seen_contents:
                    continue

                out.append(seed)
                final_seen_ids.add(sid)
                final_seen_contents.add(scontent)

                if len(out) >= max_total or neighbors_added >= max_neighbors_total:
                    continue

                per_seed_budget = neighbors_per_seed
                if per_seed_budget <= 0:
                    continue

                # Prefer in-memory links (they reflect post-evolution updates).
                mem_obj = self.memories.get(sid)
                links = list(mem_obj.links) if (mem_obj and getattr(mem_obj, 'links', None)) else (seed.get('links') or [])

                # Rank & filter neighbor candidates by absolute similarity(query, neighbor_content)
                # when thresholding is enabled.
                if neighbor_similarity_threshold is not None and query_vec is not None:
                    candidate_ids: List[str] = []
                    candidate_texts: List[str] = []
                    for lid in links:
                        if not lid or lid in final_seen_ids:
                            continue
                        neighbor = self.memories.get(lid)
                        if not neighbor:
                            continue
                        ncontent = (getattr(neighbor, "content", "") or "").strip()
                        if not ncontent or ncontent in final_seen_contents:
                            continue
                        candidate_ids.append(lid)
                        candidate_texts.append(ncontent)

                    if candidate_ids:
                        try:
                            n_embs = self.retriever.embedding_function(candidate_texts)
                            n_mat = np.asarray(n_embs, dtype=float)
                            sims = cosine_similarity(query_vec, n_mat)[0]
                            scored = sorted(
                                zip(sims.tolist(), candidate_ids),
                                key=lambda x: x[0],
                                reverse=True,
                            )
                            links = [lid for sim, lid in scored if sim >= float(neighbor_similarity_threshold)]
                        except Exception as exc:
                            logger.warning(f"Could not compute neighbor similarities: {exc}")
                            # fall back to original link order
                            links = [lid for lid in candidate_ids]

                added_here = 0
                for link_id in links:
                    if len(out) >= max_total or neighbors_added >= max_neighbors_total or added_here >= per_seed_budget:
                        break
                    if not link_id or link_id in final_seen_ids:
                        continue

                    neighbor = self.memories.get(link_id)
                    if not neighbor:
                        continue
                    ncontent = (neighbor.content or '').strip()
                    if not ncontent or ncontent in final_seen_contents:
                        continue

                    out.append({
                        'id': link_id,
                        'content': ncontent,
                        'context': getattr(neighbor, 'context', ''),
                        'keywords': getattr(neighbor, 'keywords', []),
                        'tags': getattr(neighbor, 'tags', []),
                        'links': getattr(neighbor, 'links', []),
                        'timestamp': getattr(neighbor, 'timestamp', ''),
                        # 'category': getattr(neighbor, 'category', 'Uncategorized'),
                        'is_neighbor': True,
                        # If neighbor was also retrieved in seeds, reuse its distance score.
                        **({'score': seed_distance_by_id[link_id]} if link_id in seed_distance_by_id else {}),
                    })
                    final_seen_ids.add(link_id)
                    final_seen_contents.add(ncontent)
                    neighbors_added += 1
                    added_here += 1

            self._dbg(
                f"[memory] search_agentic: query={query!r} seeds={len(seeds)} returned={len(out[:max_total])} neighbors_added={neighbors_added}"
            )
            return out[:max_total]
        except Exception as e:
            logger.error(f"Error in search_agentic: {str(e)}")
            return []

    def process_memory(self, note: MemoryNote) -> Tuple[bool, MemoryNote]:
        """Process a memory note and determine if it should evolve.
        
        Args:
            note: The memory note to process
            
        Returns:
            Tuple[bool, MemoryNote]: (should_evolve, processed_note)
        """
        # For first memory or testing, just return the note without evolution
        if not self.memories:
            return False, note
            
        try:
            # Get nearest neighbors
            neighbors_text, neighbor_ids = self.find_related_memories(note.content, k=5)
            if not neighbors_text or not neighbor_ids:
                return False, note
                
            # Format neighbors for LLM - in this case, neighbors_text is already formatted
            
            # Query LLM for evolution decision
            prompt = self._evolution_system_prompt.format(
                content=note.content,
                context=note.context,
                keywords=note.keywords,
                nearest_neighbors_memories=neighbors_text,
                neighbor_number=len(neighbor_ids)
            )
            
            try:
                response = self.llm_controller.llm.get_completion(
                    prompt,
                    response_format={"type": "json_schema", "json_schema": {
                        "name": "response",
                        "schema": {
                            "type": "object",
                            "properties": {
                                "should_evolve": {
                                    "type": "boolean"
                                },
                                "actions": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "suggested_connections": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "new_context_neighborhood": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "tags_to_update": {
                                    "type": "array",
                                    "items": {
                                        "type": "string"
                                    }
                                },
                                "new_tags_neighborhood": {
                                    "type": "array",
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "string"
                                        }
                                    }
                                }
                            },
                            "required": ["should_evolve", "actions", "suggested_connections", 
                                      "tags_to_update", "new_context_neighborhood", "new_tags_neighborhood"],
                            "additionalProperties": False
                        },
                        "strict": True
                    }}
                )
                
                response_json = json.loads(response)
                # print(f"response_json (process_memory): {response_json}")
                should_evolve = response_json["should_evolve"]
                
                if should_evolve:
                    actions = response_json["actions"]
                    for action in actions:
                        if action == "strengthen":
                            suggest_connections = response_json["suggested_connections"]
                            new_tags = response_json["tags_to_update"]
                            if isinstance(suggest_connections, list):
                                note.links.extend(suggest_connections)
                                for connection in suggest_connections:
                                    self.memories[connection].links.append(note.id)
                            if isinstance(new_tags, list):
                                note.tags = new_tags
                        elif action == "update_neighbor":
                            new_context_neighborhood = response_json["new_context_neighborhood"]
                            new_tags_neighborhood = response_json["new_tags_neighborhood"]
                            for i, neighbor_id in enumerate(neighbor_ids):
                                if i >= len(new_tags_neighborhood) or i >= len(new_context_neighborhood):
                                    break
                                neighbor = self.memories.get(neighbor_id)
                                if not neighbor:
                                    continue
                                neighbor.tags = new_tags_neighborhood[i]
                                neighbor.context = new_context_neighborhood[i]
                                self.memories[neighbor_id] = neighbor
                                
                return should_evolve, note
                
            except (json.JSONDecodeError, KeyError, Exception) as e:
                logger.error(f"Error in memory evolution: {str(e)}")
                # print(f"Error in memory evolution: {str(e)}")
                return False, note
                
        except Exception as e:
            # For testing purposes, catch all exceptions and return the original note
            logger.error(f"Error in process_memory: {str(e)}")
            # print(f"Error in process_memory: {str(e)}")
            return False, note
