-- ============================================================
-- Supabase Schema for Buddy AI Agent
-- Run this in your Supabase SQL Editor:
-- https://supabase.com/dashboard/project/yibfhnfrobapvgjivcxd/sql/new
-- ============================================================

-- 1. Create `notes` table
create table if not exists public.notes (
  id uuid default gen_random_uuid() primary key,
  user_id uuid references auth.users(id) on delete cascade not null,
  title text not null,
  content text not null,
  created_at timestamp with time zone default timezone('utc'::text, now()) not null
);

-- 2. Create `chats` table (for conversation history per user)
create table if not exists public.chats (
  id uuid default gen_random_uuid() primary key,
  user_id uuid references auth.users(id) on delete cascade not null,
  title text default 'New Conversation',
  messages jsonb default '[]'::jsonb not null,
  created_at timestamp with time zone default timezone('utc'::text, now()) not null,
  updated_at timestamp with time zone default timezone('utc'::text, now()) not null
);

-- 3. Enable Row Level Security (RLS)
alter table public.notes enable row level security;
alter table public.chats enable row level security;

-- 4. RLS Policies for Notes
create policy "Users can view their own notes" 
  on public.notes for select 
  using (auth.uid() = user_id);

create policy "Users can insert their own notes" 
  on public.notes for insert 
  with check (auth.uid() = user_id);

create policy "Users can update their own notes" 
  on public.notes for update 
  using (auth.uid() = user_id);

create policy "Users can delete their own notes" 
  on public.notes for delete 
  using (auth.uid() = user_id);

-- 5. RLS Policies for Chats
create policy "Users can view their own chats" 
  on public.chats for select 
  using (auth.uid() = user_id);

create policy "Users can insert their own chats" 
  on public.chats for insert 
  with check (auth.uid() = user_id);

create policy "Users can update their own chats" 
  on public.chats for update 
  using (auth.uid() = user_id);

create policy "Users can delete their own chats" 
  on public.chats for delete 
  using (auth.uid() = user_id);
