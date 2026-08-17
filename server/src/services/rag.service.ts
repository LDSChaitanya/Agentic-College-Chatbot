import path from "node:path";
import { fileURLToPath } from "node:url";
import { MongoClient } from "mongodb";
import {
  ChatGoogleGenerativeAI,
  GoogleGenerativeAIEmbeddings,
} from "@langchain/google-genai";
import { MongoDBAtlasVectorSearch } from "@langchain/mongodb";
import { TextLoader } from "@langchain/classic/document_loaders/fs/text";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";

// ---- __dirname for ESM ----
const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

// ---- MongoDB native client ----
let mongoClient: MongoClient | null = null;

const getMongoClient = async (): Promise<MongoClient> => {
  if (!mongoClient) {
    mongoClient = new MongoClient(process.env.MONGODB_URI || "");
    await mongoClient.connect();
  }
  return mongoClient;
};

// ---- Google GenAI Embeddings ----
const getEmbeddings = (): GoogleGenerativeAIEmbeddings => {
  if (!process.env.GOOGLE_API_KEY) {
    throw new Error("GOOGLE_API_KEY is not set in .env!");
  }
  return new GoogleGenerativeAIEmbeddings({
    apiKey: process.env.GOOGLE_API_KEY,
    model: "gemini-embedding-001",
  });
};

const calculateCosineSimilarity = (vecA: number[], vecB: number[]): number => {
  if (!vecA || !vecB || vecA.length === 0 || vecB.length === 0) return 0;
  let dotProduct = 0;
  let normA = 0;
  let normB = 0;
  const len = Math.min(vecA.length, vecB.length);
  for (let i = 0; i < len; i++) {
    const a = vecA[i] ?? 0;
    const b = vecB[i] ?? 0;
    dotProduct += a * b;
    normA += a * a;
    normB += b * b;
  }
  if (normA === 0 || normB === 0) return 0;
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
};

// ---- Vector Store ----
const getVectorStore = async (indexName = "edureach_vector_index") => {
  const client = await getMongoClient();
  const collection = client.db("edureach_db").collection("knowledge_docs");

  return new MongoDBAtlasVectorSearch(getEmbeddings(), {
    collection: collection as any,
    indexName,
    textKey: "text",
    embeddingKey: "embedding",
  });
};

// --- Initialize Knowledge Base ---
export const initializeKnowledgeBase = async (): Promise<void> => {
  const client = await getMongoClient();
  const collection = client.db("edureach_db").collection("knowledge_docs");

  // Check if docs exist WITH valid embeddings
  const docWithEmbedding = await collection.findOne({
    embedding: { $exists: true, $not: { $size: 0 } },
  });

  if (docWithEmbedding) {
    const count = await collection.countDocuments();
    console.log(`Knowledge base ready (${count} chunks with embeddings)`);
    return;
  }

  // If docs exist but embeddings are empty → delete and re-index
  const existingCount = await collection.countDocuments();
  if (existingCount > 0) {
    console.log(`Found ${existingCount} chunks with EMPTY embeddings — deleting & re-indexing...`);
    await collection.deleteMany({});
  }

  console.log("Indexing knowledge base...");

  const embeddings = getEmbeddings();
  try {
    const testResult = await embeddings.embedQuery("test");
    console.log(`API key OK — embedding dimensions: ${testResult.length}`);
  } catch (error: any) {
    console.error("Embedding test failed!");
    console.error("   Error:", error.message || error);
    throw error;
  }

  // LOAD
  const filePath = path.join(__dirname, "../../knowledge-base/edureach-knowledge.txt");
  const loader = new TextLoader(filePath);
  const docs = await loader.load();
  if (docs.length === 0) {
    throw new Error("No documents found in knowledge base file");
  }
  const totalCharacters = docs.reduce(
    (sum: number, doc: any) => sum + doc.pageContent.length,
    0
  );
  console.log(`Loaded ${totalCharacters} characters`);

  // SPLIT
  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: 1000,
    chunkOverlap: 200,
  });
  const allSplits = await splitter.splitDocuments(docs);
  console.log(`Split into ${allSplits.length} chunks`);

  // EMBED + STORE
  const vectorStore = new MongoDBAtlasVectorSearch(embeddings, {
    collection: collection as any,
    indexName: "edureach_vector_index",
    textKey: "text",
    embeddingKey: "embedding",
  });

  await vectorStore.addDocuments(allSplits);

  const verifyDoc = await collection.findOne({
    embedding: { $exists: true, $not: { $size: 0 } },
  });

  if (verifyDoc && Array.isArray(verifyDoc.embedding) && verifyDoc.embedding.length > 0) {
    console.log(`${allSplits.length} chunks stored (${verifyDoc.embedding.length}D embeddings)`);
  } else {
    await collection.deleteMany({});
    throw new Error("Embeddings are empty! Google API returned no vectors.");
  }
};

// --- Hybrid Knowledge Retriever ---
export const retrieveKnowledge = async (query: string, topK = 4): Promise<string> => {
  const client = await getMongoClient();
  const collection = client.db("edureach_db").collection("knowledge_docs");

  // 1. Try MongoDB Atlas Vector Search
  const indexNames = ["edureach_vector_index", "edureachvectorindex"];
  for (const idx of indexNames) {
    try {
      const vectorStore = await getVectorStore(idx);
      const docs = await vectorStore.similaritySearch(query, topK);
      if (docs && docs.length > 0) {
        return docs
          .map((doc, i) => `[Source Chunk ${i + 1}]\n${doc.pageContent}`)
          .join("\n\n---\n\n");
      }
    } catch {
      // Continue to next attempt
    }
  }

  // 2. Local Cosine Similarity Search over in-database embeddings
  try {
    const allDocs = await collection.find({}).toArray();
    if (allDocs && allDocs.length > 0) {
      const embeddings = getEmbeddings();
      const queryVec = await embeddings.embedQuery(query);

      const scored = allDocs
        .map((doc) => ({
          text: (doc.text as string) || "",
          source: (doc.metadata as any)?.source || "EduReach Knowledge Base",
          score: Array.isArray(doc.embedding)
            ? calculateCosineSimilarity(queryVec, doc.embedding as number[])
            : 0,
        }))
        .filter((d) => d.text.trim().length > 0);

      scored.sort((a, b) => b.score - a.score);
      const topDocs = scored.slice(0, topK);

      if (topDocs.length > 0 && (topDocs[0]?.score ?? 0) > 0.1) {
        return topDocs
          .map((doc, i) => `[Knowledge Source ${i + 1}]\n${doc.text}`)
          .join("\n\n---\n\n");
      }
    }
  } catch (err) {
    console.warn("Local vector search fallback failed:", err);
  }

  // 3. Keyword / Substring Fallback
  try {
    const allDocs = await collection.find({}).toArray();
    if (allDocs && allDocs.length > 0) {
      const queryWords = query.toLowerCase().split(/\s+/).filter((w) => w.length > 2);
      const scored = allDocs.map((doc) => {
        const text = ((doc.text as string) || "").toLowerCase();
        let matchCount = 0;
        for (const word of queryWords) {
          if (text.includes(word)) matchCount++;
        }
        return { text: (doc.text as string) || "", score: matchCount };
      });
      scored.sort((a, b) => b.score - a.score);
      const topDocs = scored.slice(0, topK).filter((d) => d.score > 0);
      if (topDocs.length > 0) {
        return topDocs.map((d, i) => `[Text Chunk ${i + 1}]\n${d.text}`).join("\n\n---\n\n");
      }

      // Return first 3 docs if no specific match
      return allDocs
        .slice(0, 3)
        .map((d, i) => `[General Info ${i + 1}]\n${d.text}`)
        .join("\n\n---\n\n");
    }
  } catch (err) {
    console.error("Keyword fallback failed:", err);
  }

  return "No knowledge base documents found.";
};

// --- Main RAG Response Generator ---
export const getRAGResponse = async (question: string): Promise<string> => {
  const context = await retrieveKnowledge(question);

  const preferredModel = process.env.GOOGLE_GENAI_MODEL || "gemini-flash-latest";
  const fallbackModels = [
    preferredModel,
    "gemini-flash-latest",
    "gemini-3.7-flash",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
  ];
  // Remove duplicates while preserving priority order
  const uniqueModels = Array.from(new Set(fallbackModels));

  const systemPrompt = `You are EduReach Bot, an intelligent, polite, and helpful AI counselor for EduReach College, Hyderabad.
Your goal is to assist prospective students, parents, and visitors by answering their questions accurately based on the college knowledge base provided below.

Guidelines:
1. Provide concise, clear, and well-structured answers using bullet points where helpful.
2. If the user asks about courses, eligibility, fees, admissions, placements, mentors, or campus facilities, use the exact facts from the context.
3. If the user asks for information not covered in the knowledge base, politely say: "I don't have that exact detail right now. You can click 'Talk to Us' or request a callback to speak directly with an EduReach admissions counselor."
4. Be welcoming, encouraging, and enthusiastic about student success at EduReach.

--- KNOWLEDGE BASE CONTEXT ---
${context}
------------------------------`;

  let lastError: any = null;

  for (const modelName of uniqueModels) {
    try {
      const llm = new ChatGoogleGenerativeAI({
        apiKey: process.env.GOOGLE_API_KEY || "",
        model: modelName,
        temperature: Number(process.env.GENAI_TEMPERATURE) || 0.4,
      });

      const response = await llm.invoke([
        { role: "system", content: systemPrompt },
        { role: "user", content: question },
      ]);

      const content = response.content;
      if (typeof content === "string") return content;
      if (Array.isArray(content)) {
        return content
          .map((part) => (typeof part === "string" ? part : JSON.stringify(part)))
          .join("\n");
      }
      return String(content);
    } catch (err: any) {
      lastError = err;
      const status = err?.status || err?.statusCode || null;
      const msg = String(err?.message || err || "").toLowerCase();

      console.warn(`Model ${modelName} encountered error:`, err?.message || err);

      if (status === 404 || msg.includes("not found") || msg.includes("no longer available")) {
        console.log(`Skipping unavailable model ${modelName}, trying next...`);
        continue;
      }
    }
  }

  // Handle quota or general errors with contextual fallback
  console.error("All GenAI models failed:", lastError);
  const errMsg = String(lastError?.message || lastError || "").toLowerCase();
  if (errMsg.includes("quota") || errMsg.includes("rate limit") || lastError?.status === 429) {
    return (
      "Our AI counselor is experiencing high demand right now. Here is the relevant information from our knowledge base:\n\n" +
      context
    );
  }

  return "I'm having trouble retrieving a live answer at the moment. Please feel free to click 'Talk to Us' or ask again in a moment!";
};
