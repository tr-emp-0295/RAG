import express from "express"
import dotenv from "dotenv"
import { ChatGroq } from "@langchain/groq";
import fs from "fs";
import { PDFParse } from "pdf-parse";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";
import { QdrantVectorStore } from "@langchain/qdrant";


dotenv.config();
const app = express();
app.use(express.json());
const PORT=5000;


//Uploading file to vector DataBase
const upload = async() => {
  const pdfPath = "./resume.pdf";
  const buffer = fs.readFileSync(pdfPath);
  const pdfResult = new PDFParse({data:buffer});
  const result = await pdfResult.getText()
  const text = result.text
  const splitter = new RecursiveCharacterTextSplitter({ chunkSize: 100, chunkOverlap: 200 })
  const docs = await splitter.createDocuments([text])
  await vectorStore.addDocuments(docs)  
}


//Creating embedding on the data 
const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "gemini-embedding-001", // 3072 dimensions by default
  taskType: TaskType.RETRIEVAL_DOCUMENT,
  title: "Document title",
});


//Creating/configuring vector database
const vectorStore = await QdrantVectorStore.fromExistingCollection(embeddings, {
  url: process.env.QDRANT_URL,
  collectionName: "langchainjs-testing",
});

//this is how we cnfigure our llm
const llm = new ChatGroq({
  model: "openai/gpt-oss-120b",
});


//Endpoint to test our agent
app.post("/ai", async (req, res) => {
      const {input} = req.body;
      const docs = vectorStore.similaritySearch(input, 5);
      const context = docs.map(k => k.pageContent).join("/n")
      const response = await llm.invoke(context)
    res.status(200).json({"ai": response.content});
});



//Listening Port
app.listen(PORT, ()=> {
    console.log(`Server is running on port ${PORT}.`)
})